import glob
import importlib
import yaml
import sys
import os
import re
import math
from datetime import datetime

import torch
import torch.optim as optim


def create_teacher(hypes, device):
    """Load a frozen teacher for explicitly enabled DiscoNet distillation."""
    if hypes["model"]["core_method"] != "disconet":
        return None
    kd_flag = hypes["fusion"]["args"].get("kd_flag", False)
    kd_weight = hypes["loss"]["args"].get("kd_weight", 0.0)
    if not math.isfinite(kd_weight) or kd_weight < 0:
        raise ValueError("kd_weight must be finite and nonnegative")
    if bool(kd_flag) != (kd_weight > 0):
        raise ValueError("Enable kd_flag and a positive kd_weight together, or disable both")
    if not kd_flag:
        return None
    config = hypes.get("teacher", {})
    checkpoint_path = config.get("checkpoint")
    if not checkpoint_path:
        raise ValueError("DiscoNet distillation requires teacher.checkpoint")
    teacher_model = {
        "core_method": config.get("core_method", "teacher_net"),
        "args": config.get("args", hypes["model"]["args"]),
    }
    if teacher_model["core_method"] != "teacher_net":
        raise ValueError("DiscoNet distillation requires a compatible TeacherNet")
    teacher = create_model({"model": teacher_model})
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    teacher.load_state_dict(checkpoint, strict=True)
    teacher.to(device)
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher


def forward_loss(model, criterion, batch_data, teacher=None):
    """Run ordinary detection or student/teacher loss under the caller's AMP context."""
    if teacher is None:
        return criterion(model(batch_data), batch_data["label_dict"])
    if not batch_data.get("kd_flag", False) or "teacher_bev_seq" not in batch_data:
        raise ValueError("Distillation requires kd_flag and teacher_bev_seq in the collated batch")
    teacher.eval()
    with torch.no_grad():
        teacher_output = teacher({"bev_seq": batch_data["teacher_bev_seq"]})
    return criterion(model(batch_data), batch_data["label_dict"], teacher_output_dict=teacher_output)


def load_saved_model(saved_path, model):
    """
    Load saved model if exiseted

    Parameters
    __________
    saved_path : str
       model saved path
    model : opencood object
        The model instance.

    Returns
    -------
    model : opencood object
        The model instance loaded pretrained params.
    """
    assert os.path.exists(saved_path), "{} not found".format(saved_path)

    def findLastCheckpoint(save_dir):
        if os.path.exists(os.path.join(saved_path, "latest.pth")):
            return 10000
        file_list = glob.glob(os.path.join(save_dir, "*epoch*.pth"))
        if file_list:
            epochs_exist = []
            for file_ in file_list:
                result = re.findall(".*epoch(.*).pth.*", file_)
                epochs_exist.append(int(result[0]))
            initial_epoch_ = max(epochs_exist)
        else:
            initial_epoch_ = 0
        return initial_epoch_

    initial_epoch = findLastCheckpoint(saved_path)
    if initial_epoch > 0:
        model_file = os.path.join(saved_path, "net_epoch%d.pth" % initial_epoch) if initial_epoch != 10000 else os.path.join(saved_path, "latest.pth")
        print("resuming by loading epoch %d" % initial_epoch)
        checkpoint = torch.load(model_file, map_location="cpu")
        model.load_state_dict(checkpoint, strict=False)

        del checkpoint

    return initial_epoch, model


def setup_train(hypes):
    """
    Create folder for saved model based on current timestep and model name

    Parameters
    ----------
    hypes: dict
        Config yaml dictionary for training:
    """
    model_name = hypes["name"]
    current_time = datetime.now()

    folder_name = current_time.strftime("_%Y_%m_%d_%H_%M_%S")
    folder_name = model_name + folder_name

    current_path = os.path.dirname(__file__)
    current_path = os.path.join(current_path, "../logs")

    full_path = os.path.join(current_path, folder_name)

    if not os.path.exists(full_path):
        if not os.path.exists(full_path):
            try:
                os.makedirs(full_path)
            except FileExistsError:
                pass
        # save the yaml file
        save_name = os.path.join(full_path, "config.yaml")
        with open(save_name, "w") as outfile:
            yaml.dump(hypes, outfile)

    return full_path


def create_model(hypes):
    """
    Import the module "models/[model_name].py

    Parameters
    __________
    hypes : dict
        Dictionary containing parameters.

    Returns
    -------
    model : opencood,object
        Model object.
    """
    backbone_name = hypes["model"]["core_method"]
    backbone_config = hypes["model"]["args"]

    model_filename = "opencood.models." + backbone_name
    model_lib = importlib.import_module(model_filename)
    model = None
    target_model_name = backbone_name.replace("_", "")

    for name, cls in model_lib.__dict__.items():
        if name.lower() == target_model_name.lower():
            model = cls

    if model is None:
        print(
            "backbone not found in models folder. Please make sure you "
            "have a python file named %s and has a class "
            "called %s ignoring upper/lower case" % (model_filename, target_model_name)
        )
        exit(0)
    instance = model(backbone_config)
    return instance


def create_loss(hypes):
    """
    Create the loss function based on the given loss name.

    Parameters
    ----------
    hypes : dict
        Configuration params for training.
    Returns
    -------
    criterion : opencood.object
        The loss function.
    """
    loss_func_name = hypes["loss"]["core_method"]
    loss_func_config = hypes["loss"]["args"]

    loss_filename = "opencood.loss." + loss_func_name
    loss_lib = importlib.import_module(loss_filename)
    loss_func = None
    target_loss_name = loss_func_name.replace("_", "")

    for name, lfunc in loss_lib.__dict__.items():
        if name.lower() == target_loss_name.lower():
            loss_func = lfunc

    if loss_func is None:
        print(
            "loss function not found in loss folder. Please make sure you "
            "have a python file named %s and has a class "
            "called %s ignoring upper/lower case" % (loss_filename, target_loss_name)
        )
        exit(0)

    criterion = loss_func(loss_func_config)
    return criterion


def setup_optimizer(hypes, model):
    """
    Create optimizer corresponding to the yaml file

    Parameters
    ----------
    hypes : dict
        The training configurations.
    model : opencood model
        The pytorch model
    """
    method_dict = hypes["optimizer"]
    optimizer_method = getattr(optim, method_dict["core_method"], None)
    print("optimizer method is: %s" % optimizer_method)

    if not optimizer_method:
        raise ValueError("{} is not supported".format(method_dict["name"]))
    if "args" in method_dict:
        return optimizer_method(filter(lambda p: p.requires_grad, model.parameters()), lr=method_dict["lr"], **method_dict["args"])
    else:
        return optimizer_method(filter(lambda p: p.requires_grad, model.parameters()), lr=method_dict["lr"])


def setup_lr_schedular(hypes, optimizer, n_iter_per_epoch):
    """
    Set up the learning rate schedular.

    Parameters
    ----------
    hypes : dict
        The training configurations.

    optimizer : torch.optimizer
    """
    lr_schedule_config = hypes["lr_scheduler"]

    if lr_schedule_config["core_method"] == "step":
        from torch.optim.lr_scheduler import StepLR

        step_size = lr_schedule_config["step_size"]
        gamma = lr_schedule_config["gamma"]
        scheduler = StepLR(optimizer, step_size=step_size, gamma=gamma)

    elif lr_schedule_config["core_method"] == "multistep":
        from torch.optim.lr_scheduler import MultiStepLR

        milestones = lr_schedule_config["step_size"]
        gamma = lr_schedule_config["gamma"]
        scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=gamma)

    elif lr_schedule_config["core_method"] == "exponential":
        print("ExponentialLR is chosen for lr scheduler")
        from torch.optim.lr_scheduler import ExponentialLR

        gamma = lr_schedule_config["gamma"]
        scheduler = ExponentialLR(optimizer, gamma)

    elif lr_schedule_config["core_method"] == "cosineannealwarm":
        print("cosine annealing is chosen for lr scheduler")
        from timm.scheduler.cosine_lr import CosineLRScheduler

        num_steps = lr_schedule_config["epoches"] * n_iter_per_epoch
        warmup_lr = lr_schedule_config["warmup_lr"]
        warmup_steps = lr_schedule_config["warmup_epoches"] * n_iter_per_epoch
        lr_min = lr_schedule_config["lr_min"]

        scheduler = CosineLRScheduler(
            optimizer,
            t_initial=num_steps,
            lr_min=lr_min,
            warmup_lr_init=warmup_lr,
            warmup_t=warmup_steps,
            cycle_limit=1,
            t_in_epochs=False,
        )
    else:
        sys.exit("not supported lr schedular")

    return scheduler


def to_device(inputs, device):
    if isinstance(inputs, list):
        return [to_device(x, device) for x in inputs]
    elif isinstance(inputs, dict):
        return {k: to_device(v, device) for k, v in inputs.items()}
    else:
        if isinstance(inputs, int) or isinstance(inputs, float) or isinstance(inputs, str):
            return inputs
        return inputs.to(device)

"""
Dataset class for DiscoNet
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from opencood.data_utils.post_processor import build_postprocessor


# Instantiated dynamically through the OpenCOOD dataset registry.
class DiscoNetDataset(Dataset):  # noqa: DC03
    """
    Load synchronized agent records and prepare single-sweep BEV inputs.

    Parameters
    ----------
    params : dict
        Training configuration containing dataset paths, grid dimensions,
        anchor specifications and the maximum number of active agents.
    visualize : bool
        Prepare occupied voxel centres for visualization. Original point
        coordinates and measured intensity are unavailable in these records.
    train : bool
        Select ``root_dir`` for training or ``validate_dir`` for validation.
    communication_interface : object, optional
        Must be None. Only offline loading is supported.

    Notes
    -----
    Empty agent slots are excluded from model inputs and supervision.
    CoPerception coordinates and six-parameter box encoding are preserved.
    Prepared records require a square XY grid: the occupancy rotation swaps
    spatial dimensions while the stored label grid retains its dimensions.
    """

    def __init__(self, params, visualize=False, train=True, communication_interface=None):
        if communication_interface is not None:
            raise ValueError("DiscoNetDataset supports offline training only")
        self.params = params
        self.visualize = visualize
        root = Path(params["root_dir"] if train else params["validate_dir"])
        if not root.is_dir():
            raise FileNotFoundError(root)
        args = params["fusion"]["args"]
        self.rsu = args.get("rsu", False)
        self.kd_flag = args.get("kd_flag", False)
        if args.get("use_vis", False):
            raise ValueError("Visibility input is not supported by this DiscoNet adapter")
        # Keep the original agent IDs for selecting transformation columns.
        self.agent_dirs = sorted(
            (
                agent_dir
                for agent_dir in root.glob("agent*")
                if agent_dir.is_dir() and agent_dir.name[5:].isdigit() and (self.rsu or int(agent_dir.name[5:]) != 0)
            ),
            key=lambda agent_dir: int(agent_dir.name[5:]),
        )
        if not self.agent_dirs:
            raise ValueError(f"No agent directories in {root}")
        frame_names = [{frame_dir.name for frame_dir in agent_dir.iterdir() if frame_dir.is_dir()} for agent_dir in self.agent_dirs]
        if any(agent_frames != frame_names[0] for agent_frames in frame_names):
            raise ValueError("Agent directories must contain synchronized frames (including empty slots)")
        self.frames = sorted(frame_names[0], key=lambda frame_name: tuple(map(int, frame_name.split("_"))))
        self.grid = tuple(params["fusion"]["args"]["grid_size"])
        if self.grid[0] != self.grid[1]:
            raise ValueError(
                "DiscoNet CoPerception records require grid_size[0] == grid_size[1]: "
                "the occupancy rotation swaps X/Y dimensions, while stored labels retain their grid shape"
            )
        self.anchor_num = len(params["model"]["args"]["anchor_size"])
        self.classes = params["model"]["args"]["category_num"]
        voxel_size = params["model"]["args"].get("voxel_size", [0.25, 0.25, 0.4])
        extent = args.get("area_extents", [[-32, 32], [-32, 32], [-3, 2]])
        self.voxel_size = np.asarray(voxel_size, dtype=np.float32)
        self.minimum_voxel = np.floor(np.asarray(extent)[:, 0] / self.voxel_size)
        postprocess_params = deepcopy(params.get("postprocess", {}))
        postprocess_params.setdefault("core_method", "DiscoNetPostprocessor")
        postprocess_params.setdefault("category_num", self.classes)
        anchor_args = postprocess_params.setdefault("anchor_args", {})
        anchor_args.setdefault("grid_size", self.grid)
        anchor_args.setdefault("voxel_size", voxel_size)
        anchor_args.setdefault("cav_lidar_range", np.asarray(extent).T.reshape(-1).tolist())
        anchor_args.setdefault("sizes", params["model"]["args"]["anchor_size"])
        if postprocess_params["core_method"] != "DiscoNetPostprocessor":
            raise ValueError("DiscoNetDataset requires its six-parameter BEV postprocessor")
        if (
            tuple(anchor_args["grid_size"]) != self.grid
            or not np.array_equal(anchor_args["sizes"], params["model"]["args"]["anchor_size"])
            or not np.array_equal(anchor_args["voxel_size"], voxel_size)
            or not np.array_equal(anchor_args["cav_lidar_range"], np.asarray(extent).T.reshape(-1))
            or postprocess_params["category_num"] != self.classes
        ):
            raise ValueError("DiscoNet postprocessor geometry and classes must match the dataset/model")
        self.post_processor = build_postprocessor(postprocess_params, train)
        self.anchors_map = self.post_processor.generate_anchor_box()
        self.max_cav = params["train_params"]["max_cav"]
        if not self.frames:
            raise ValueError(f"No frames in {root}")

    def __len__(self):
        """Return the number of synchronized frames."""
        return len(self.frames)

    def __getitem__(self, index):
        """
        Load one frame and prepare all active agents in their local frames.

        Parameters
        ----------
        index : int
            Index of the synchronized frame.

        Returns
        -------
        processed_data_dict : dict
            Per-agent BEV inputs, labels, original agent IDs and pairwise
            transformations padded to ``max_cav``.
        """
        records = []
        agent_ids = []
        frame_name = self.frames[index]

        for agent_dir in self.agent_dirs:
            record_path = agent_dir / frame_name / "0.npy"
            record = np.load(record_path, allow_pickle=True).item()
            if isinstance(record, dict):
                records.append(record)
                agent_ids.append(int(agent_dir.name[5:]))

        if not records or len(records) > self.max_cav:
            raise ValueError(f"Invalid active agent count for {frame_name}: {len(records)}")

        decoded_records = [self.decode_record(record) for record in records]
        pairwise_t_matrix = np.tile(np.eye(4, dtype=np.float32), (self.max_cav, self.max_cav, 1, 1))

        # Upstream stores [target, source]. Our fusion consumes [source, target].
        for target_index, record in enumerate(decoded_records):
            for source_index, agent_id in enumerate(agent_ids):
                column = agent_id if self.rsu else agent_id - 1
                pairwise_t_matrix[source_index, target_index] = record["trans_matrices"][column]

        # Flatten anchor dimensions for the existing classification/regression heads.
        label_dict = {
            "cls_targets": np.stack([record["labels"].reshape(*record["labels"].shape[:2], -1) for record in decoded_records]),
            "reg_targets": np.stack([record["reg_targets"][..., 0, :].reshape(*record["labels"].shape[:2], -1) for record in decoded_records]),
            "reg_loss_mask": np.stack(
                [np.repeat(record["reg_loss_mask"], 6, axis=-1).reshape(*record["labels"].shape[:2], -1) for record in decoded_records]
            ),
        }
        processed_data_dict = {
            "bev_seq": np.stack([record["bev"].transpose(0, 3, 1, 2) for record in decoded_records]),
            "pairwise_t_matrix": pairwise_t_matrix,
            "agent_ids": agent_ids,
            "frame": frame_name,
            "target_agent_ids": np.array([record["target_agent_id"] for record in decoded_records], dtype=np.int64),
            "num_sensor": np.array([record["num_sensor"] for record in decoded_records], dtype=np.int64),
            "gt_max_iou": [record["gt_max_iou"] for record in decoded_records],
            "label_dict": label_dict,
        }
        if self.visualize:
            processed_data_dict["origin_lidar"] = self._voxel_centres(records[0]["voxel_indices_0"])
        if self.kd_flag:
            processed_data_dict["teacher_bev_seq"] = np.stack([record["teacher_bev"].transpose(0, 3, 1, 2) for record in decoded_records])

        return processed_data_dict

    def _voxel_centres(self, indices):
        """Return occupied cell centres with unit occupancy in the fourth column."""
        points = np.ones((len(indices), 4), dtype=np.float32)
        points[:, :3] = (indices + self.minimum_voxel + 0.5) * self.voxel_size
        return points

    def _occupancy(self, indices):
        """
        Restore occupancy from sparse voxel indices in CoPerception axes.

        Parameters
        ----------
        indices : np.ndarray
            Occupied voxel indices with shape (N, 3).

        Returns
        -------
        occupancy : np.ndarray
            Float32 BEV with shape (1, Y, X, Z).
        """
        occupancy = np.zeros(self.grid, dtype=bool)
        occupancy[tuple(indices.T)] = True
        return np.rot90(occupancy, 3)[None].astype(np.float32)

    def decode_record(self, record):
        """
        Restore one active record following CoPerception V2XSimDet.

        Parameters
        ----------
        record : dict
            Sparse detection data loaded from an agent's NPY file.

        Returns
        -------
        processed_record : dict
            BEV (1, Y, X, Z), labels (H, W, A, C), regression targets
            (H, W, A, 1, 6), mask (H, W, A, 1) and agent metadata.

        Notes
        -----
        Regression targets and labels retain their stored coordinate axes.
        Masked regression values are zeroed before selecting one prediction.
        """
        allocation_mask = record["allocation_mask"].astype(bool)
        label_shape = (*self.grid[:2], self.anchor_num)
        if allocation_mask.shape != label_shape:
            raise ValueError(f"Stored anchor grid {allocation_mask.shape} differs from config {label_shape}")
        labels = np.zeros(label_shape, dtype=np.int64)
        labels[allocation_mask] = record["label_sparse"]
        labels = np.eye(self.classes, dtype=np.float32)[labels]
        reg_target_sparse = record["reg_target_sparse"]
        reg_targets = np.zeros((*label_shape, reg_target_sparse.shape[-2], 6), dtype=reg_target_sparse.dtype)
        reg_targets[allocation_mask] = reg_target_sparse
        reg_loss_mask = record["reg_loss_mask"].astype(bool)
        reg_targets[~reg_loss_mask] = 0  # V2XSimDet zeros masked values BEFORE selecting pred_len=1.
        matrix_key = "trans_matrices" if self.rsu else "trans_matrices_no_cross_road"
        processed_record = {
            "bev": self._occupancy(record["voxel_indices_0"]),
            "labels": labels,
            "reg_targets": reg_targets[..., :1, :].astype(np.float32),
            "reg_loss_mask": reg_loss_mask[..., :1],
            "anchors_map": self.anchors_map,
            "vis_maps": np.zeros(0, dtype=np.float32),
            "trans_matrices": record[matrix_key],
            "target_agent_id": record["target_agent_id"],
            "num_sensor": record["num_sensor"],
            "gt_max_iou": record["gt_max_iou"],
        }
        if self.kd_flag:
            teacher_key = "voxel_indices_teacher" if self.rsu else "voxel_indices_teacher_no_cross_road"
            processed_record["teacher_bev"] = self._occupancy(record[teacher_key])
        return processed_record

    @staticmethod
    def collate_batch_train(batch):
        """
        Collate synchronized frames into the OpenCOOD training batch.

        Parameters
        ----------
        batch : list
            Samples returned by ``__getitem__``.

        Returns
        -------
        output_dict : dict
            Model inputs and labels under the ``ego`` key. Agent tensors
            are concatenated; ``record_len`` preserves scene boundaries.
        """
        label_dict = {
            key: torch.from_numpy(np.concatenate([sample["label_dict"][key] for sample in batch]))
            for key in ("cls_targets", "reg_targets", "reg_loss_mask")
        }
        ego_dict = {
            "bev_seq": torch.from_numpy(np.concatenate([sample["bev_seq"] for sample in batch])),
            "record_len": torch.tensor([len(sample["agent_ids"]) for sample in batch]),
            "pairwise_t_matrix": torch.from_numpy(np.stack([sample["pairwise_t_matrix"] for sample in batch])),
            "label_dict": label_dict,
            "target_agent_ids": torch.from_numpy(np.concatenate([sample["target_agent_ids"] for sample in batch])),
            "num_sensor": torch.from_numpy(np.concatenate([sample["num_sensor"] for sample in batch])),
            "gt_max_iou": [[torch.from_numpy(value) for value in sample["gt_max_iou"]] for sample in batch],
        }
        if "teacher_bev_seq" in batch[0]:
            ego_dict["kd_flag"] = True
            ego_dict["teacher_bev_seq"] = torch.from_numpy(np.concatenate([sample["teacher_bev_seq"] for sample in batch]))

        return {"ego": ego_dict}

    def collate_batch_test(self, batch):
        """
        Collate one scene for the standard intermediate-fusion evaluator.

        The first active agent is the evaluation ego. Other agents participate
        in feature fusion, but their local detections are not pooled with ego.
        """
        if len(batch) != 1:
            raise ValueError("DiscoNet evaluation requires batch_size=1")
        output_dict = self.collate_batch_train(batch)
        output_dict["ego"]["kd_flag"] = False
        output_dict["ego"].pop("teacher_bev_seq", None)
        points = batch[0].get("origin_lidar")
        if points is None:
            # Undo the input rotation to recover the stored voxel coordinates.
            occupancy = batch[0]["bev_seq"][0, 0].transpose(1, 2, 0)
            points = self._voxel_centres(np.argwhere(np.rot90(occupancy, 1)))
        output_dict["ego"]["origin_lidar"] = torch.from_numpy(points[None])
        return output_dict

    def post_process(self, data_dict, output_dict):
        """Delegate prediction and GT decoding to the configured postprocessor."""
        pred_box_tensor, pred_score = self.post_processor.post_process(data_dict, output_dict)
        gt_box_tensor = self.post_processor.generate_gt_bbx(data_dict)
        return pred_box_tensor, pred_score, gt_box_tensor

    def visualize_result(self, pred_box_tensor, gt_tensor, pcd, show_vis, save_path, dataset=None):
        """Draw BEV detections over occupied voxel centres."""
        self.post_processor.visualize(pred_box_tensor, gt_tensor, pcd, show_vis, save_path, dataset=dataset)

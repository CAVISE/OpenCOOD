"""CoPerception six-parameter BEV decoding for DiscoNet evaluation."""

import numpy as np
import torch

from opencood.data_utils.post_processor.base_postprocessor import BasePostprocessor
from opencood.utils import box_utils


class DiscoNetPostprocessor(BasePostprocessor):
    def __init__(self, anchor_params, train):
        super(DiscoNetPostprocessor, self).__init__(anchor_params, train)
        args = anchor_params["anchor_args"]
        self.grid = tuple(args["grid_size"])
        self.classes = anchor_params.get("category_num", 2)
        anchors = np.asarray(args["sizes"], dtype=np.float64)
        self.anchor_num = len(anchors)
        voxel_size = args["voxel_size"]
        extent = np.asarray(args["cav_lidar_range"]).reshape(2, 3).T
        if voxel_size[0] != voxel_size[1]:
            raise ValueError("CoPerception det anchors require isotropic XY voxel size")
        self.anchors_map = np.zeros((*self.grid[:2], self.anchor_num, 6), dtype=np.float32)
        self.anchors_map[..., 0] = (np.arange(self.grid[1]) * voxel_size[0] + extent[0][0] + voxel_size[0] / 2)[None, :, None]
        self.anchors_map[..., 1] = (np.arange(self.grid[0]) * voxel_size[1] + extent[1][0] + voxel_size[1] / 2)[:, None, None]
        self.anchors_map[..., 2:4] = anchors[:, :2]
        self.anchors_map[..., 4] = np.sin(anchors[:, 2])
        self.anchors_map[..., 5] = np.cos(anchors[:, 2])

    def generate_anchor_box(self):
        """Return the BEV anchors used by the prepared CoPerception records."""
        return self.anchors_map

    @staticmethod
    def _decode_boxes(regression, anchors):
        """Decode CoPerception six-value anchor residuals to BEV corners."""
        sizes = anchors[:, 2:4] / torch.exp(regression[:, 2:4])
        centres = anchors[:, :2] - sizes * regression[:, :2]
        sin_angle = anchors[:, 4] * regression[:, 5] + anchors[:, 5] * regression[:, 4]
        cos_angle = anchors[:, 5] * regression[:, 5] - anchors[:, 4] * regression[:, 4]
        corner_offsets = regression.new_tensor([[-0.5, 0.5], [0.5, 0.5], [0.5, -0.5], [-0.5, -0.5]])
        corners = corner_offsets[None] * sizes[:, None]
        x = corners[..., 0] * cos_angle[:, None] + corners[..., 1] * sin_angle[:, None]
        y = -corners[..., 0] * sin_angle[:, None] + corners[..., 1] * cos_angle[:, None]
        return torch.stack([x, y], dim=-1) + centres[:, None]

    def post_process(self, data_dict, output_dict):
        """
        Decode ego predictions and apply score filtering and rotated NMS.

        Returns
        -------
        pred_boxes : torch.Tensor
            Ego-frame BEV corners, shape (N, 4, 2), after score filtering/NMS.
        pred_scores : torch.Tensor
            Foreground sigmoid confidence scores, shape (N,).
        """
        data = data_dict["ego"]
        if data["record_len"].numel() != 1:
            raise ValueError("DiscoNet evaluation requires one scene per batch")
        output = output_dict["ego"]
        regression = output["reg_preds"][0].reshape(-1, 6)
        scores = torch.sigmoid(output["cls_preds"][0].reshape(-1, self.classes))[:, 1]
        anchors = torch.as_tensor(self.anchors_map, device=regression.device, dtype=regression.dtype).reshape(-1, 6)
        if regression.shape[0] != anchors.shape[0] or scores.shape[0] != anchors.shape[0]:
            raise ValueError("Prediction grid and configured DiscoNet anchors do not match")
        config = self.params
        threshold = config.get("target_args", {}).get("score_threshold", 0.2)
        selected = torch.where(torch.isfinite(scores) & (scores > threshold) & torch.isfinite(regression).all(dim=1))[0]
        # Bound polygon construction and NMS cost before decoding dense grids.
        limit = int(config.get("pre_nms_topk", 1000))
        if limit <= 0 or int(config.get("max_num", 100)) <= 0:
            raise ValueError("pre_nms_topk and max_num must be positive")
        if len(selected) > limit:
            selected = selected[torch.topk(scores[selected], limit).indices]
        pred_boxes = self._decode_boxes(regression[selected], anchors[selected])
        pred_scores = scores[selected]
        valid = torch.isfinite(pred_boxes).all(dim=(1, 2))
        edge_x = pred_boxes[:, 1] - pred_boxes[:, 0]
        edge_y = pred_boxes[:, 3] - pred_boxes[:, 0]
        area = torch.abs(edge_x[:, 0] * edge_y[:, 1] - edge_x[:, 1] * edge_y[:, 0])
        valid &= torch.isfinite(area) & (area > 0)
        pred_boxes, pred_scores = pred_boxes[valid], pred_scores[valid]
        if len(pred_boxes):
            keep = box_utils.nms_rotated(pred_boxes, pred_scores, config.get("nms_thresh", 0.15))
            keep = torch.as_tensor(keep[: int(config.get("max_num", 100))], device=pred_boxes.device, dtype=torch.long)
            pred_boxes, pred_scores = pred_boxes[keep], pred_scores[keep]

        return pred_boxes, pred_scores

    def generate_gt_bbx(self, data_dict):
        """Restore ego GT corners at the stored best-IoU anchor per object."""
        data = data_dict["ego"]
        if data["record_len"].numel() != 1:
            raise ValueError("DiscoNet evaluation requires one scene per batch")
        gt_regression = data["label_dict"]["reg_targets"][0].reshape(*self.grid[:2], self.anchor_num, 6)
        gt_indices = data["gt_max_iou"][0][0].reshape(-1, 4)[:, :3].to(device=gt_regression.device, dtype=torch.long)
        indices = tuple(gt_indices.T)
        gt_values = gt_regression[indices]
        anchors = torch.as_tensor(self.anchors_map, device=gt_values.device, dtype=gt_values.dtype)
        return self._decode_boxes(gt_values, anchors[indices])

    def visualize(self, pred_box_tensor, gt_tensor, pcd, show_vis, save_path, dataset=None):
        """Render BEV boxes and occupied voxel centres, without inventing raw points."""
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection

        def as_numpy(value):
            return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)

        points = as_numpy(pcd).reshape(-1, pcd.shape[-1])
        bounds = self.params["anchor_args"]["cav_lidar_range"]
        figure, axes = plt.subplots(figsize=(8, 8))
        try:
            axes.set_facecolor("black")
            axes.scatter(points[:, 0], points[:, 1], s=0.2, c="white")
            for boxes, color, label in ((gt_tensor, "lime", "GT"), (pred_box_tensor, "red", "Prediction")):
                if boxes is not None:
                    axes.add_collection(PolyCollection(as_numpy(boxes), facecolors="none", edgecolors=color, linewidths=1, label=label))
            axes.set(xlim=(bounds[0], bounds[3]), ylim=(bounds[1], bounds[4]), xlabel="x (m)", ylabel="y (m)")
            axes.set_aspect("equal")
            axes.set_title("DiscoNet: occupied voxel centres")
            axes.legend()
            if save_path:
                figure.savefig(save_path, bbox_inches="tight")
            if show_vis:
                plt.show()
        finally:
            plt.close(figure)

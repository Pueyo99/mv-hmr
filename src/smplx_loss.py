"""SMPL-X parameter loss for multi-view human mesh recovery."""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum
from pytorch3d.transforms import (
    rotation_6d_to_matrix,
    matrix_to_rotation_6d,
    matrix_to_axis_angle,
    axis_angle_to_matrix,
)


def world_to_camera(points_w: torch.Tensor, Rt: torch.Tensor) -> torch.Tensor:
    """Transform 3D points from world to camera coordinates.

    Args:
        points_w: (..., C, N, 3) points in world coordinates.
        Rt: (..., C, 3, 4) camera extrinsic matrices.

    Returns:
        (..., C, N, 3) points in camera coordinates.
    """
    points_h = torch.cat(
        [points_w, torch.ones(*points_w.shape[:-1], 1, device=points_w.device)], dim=-1
    )  # (..., C, N, 4)
    points_c = einsum(
        Rt, points_h, "... c j i, ... c n i -> ... c n j"
    )  # (..., C, N, 3)
    return points_c


def camera_to_2d(points_c: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Project 3D points in camera coordinates to 2D pixel coordinates.

    Args:
        points_c: (..., C, N, 3) points in camera coordinates.
        K: (..., C, 3, 3) camera intrinsic matrices.

    Returns:
        (..., C, N, 2) pixel coordinates.
    """
    projected_points = points_c / points_c[..., 2:3]  # (..., C, N, 3)
    pixels = einsum(K, projected_points, "... c j i, ... c n i -> ... c n j")
    return pixels[..., :2]  # (..., C, N, 2)


class SMPLXLoss(nn.Module):
    """Loss for SMPL-X body parameters with camera-aware global orientation.

    This loss supervises:
    1. Body pose (rotation parameters)
    2. Shape (betas) and expressions
    3. Global orientation (transformed to camera coordinates)

    Args:
        weights: Dictionary of loss weights for each component
        rot_rep: Rotation representation for orientation loss ("rotmat" or "6d")
        loss_fn: Loss function type ("mse" or "l1")
    """

    def __init__(
        self,
        weights: dict,
        smplx: nn.Module = None,
        rot_rep: Literal["rotmat", "6d"] = "rotmat",
        loss_fn: Literal["mse", "l1"] = "mse",
    ):
        super().__init__()
        self.weights = weights
        self.smplx = smplx
        self.rot_rep = rot_rep

        # Select loss function
        if loss_fn == "mse":
            self.loss_fn = nn.MSELoss(reduction="none")
        elif loss_fn == "l1":
            self.loss_fn = nn.L1Loss(reduction="none")
        else:
            raise ValueError(f"Unknown loss_fn: {loss_fn}")

    def _apply_mask(
        self, loss: torch.Tensor, mask: torch.Tensor = None
    ) -> torch.Tensor:
        """Compute mean of loss tightly applied over the masked elements.

        Args:
            loss: The unreduced loss tensor.
            mask: Optional boolean mask.

        Returns:
            Scalar tensor containing the masked mean.
        """
        if mask is None:
            return loss.mean()

        # Expand mask to match the loss dimensionality (e.g. broadcast trailing dimensions)
        mask_expanded = mask
        while mask_expanded.ndim < loss.ndim:
            mask_expanded = mask_expanded.unsqueeze(-1)
        mask_expanded = mask_expanded.expand_as(loss)

        # Compute mean strictly across valid (True) elements
        valid_elements = mask_expanded.sum().clamp(min=1e-6)
        return (loss * mask_expanded).sum() / valid_elements

    def pose_loss(
        self,
        pred_pose: torch.Tensor,
        gt_pose: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict]:
        """Compute loss on body pose parameters.

        Args:
            pred_pose: (P, L, 54, 6) - Predicted full pose (global_orient + body) in 6D rotation
            gt_pose: (P, L, 54, 6) - Ground truth full pose (global_orient + body) in 6D rotation
            mask: (P, L) - Optional boolean mask for valid frames

        Returns:
            loss: Weighted pose loss
            loss_dict: Dictionary with individual loss values
        """
        # Directly compute loss on 6D representation (continuous, no discontinuities)
        pose_loss = self._apply_mask(self.loss_fn(pred_pose, gt_pose), mask)

        loss = pose_loss * self.weights.get("body_pose", 1.0)
        loss_dict = {"body_pose": pose_loss}

        return loss, loss_dict

    def shape_expression_loss(
        self,
        pred_betas: torch.Tensor,
        gt_betas: torch.Tensor,
        pred_expression: torch.Tensor,
        gt_expression: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict]:
        """Compute loss on shape and expression parameters.

        Args:
            pred_betas: (P, 10) - Predicted shape parameters
            gt_betas: (P, L, 10) - Ground truth shape parameters
            pred_expression: (P, L, 10) - Predicted expression parameters
            gt_expression: (P, L, 10) - Ground truth expression parameters
            mask: (P, L) - Optional boolean mask for valid frames

        Returns:
            loss: Weighted combined loss
            loss_dict: Dictionary with individual loss values
        """
        # Shape loss: Compare predicted (P, 10) against global person shape
        gt_betas_first = gt_betas[:, 0, :]

        # We can extract the person-level mask from the sequence mask (P, L) -> (P,)
        p_mask = mask.any(dim=1) if mask is not None else None
        betas_loss = self._apply_mask(self.loss_fn(pred_betas, gt_betas_first), p_mask)

        # Expression loss (temporal)
        expression_loss = self._apply_mask(
            self.loss_fn(pred_expression, gt_expression), mask
        )

        # Weighted sum
        loss = betas_loss * self.weights.get(
            "betas", 1.0
        ) + expression_loss * self.weights.get("expression", 1.0)

        loss_dict = {
            "betas": betas_loss,
            "expression": expression_loss,
        }

        return loss, loss_dict

    def transl_loss(
        self,
        pred_transl: torch.Tensor,
        gt_transl: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict]:
        """Compute loss on shape and expression parameters.

        Args:
            pred_transl: (P, L, 3) - Predicted translation parameters
            gt_transl: (P, L, 3) - Ground truth translation parameters
            mask: (P, L) - Optional boolean mask for valid frames

        Returns:
            loss: Weighted combined loss
            loss_dict: Dictionary with individual loss values
        """

        # Translation loss (temporal)
        transl_loss = self._apply_mask(self.loss_fn(pred_transl, gt_transl), mask)

        # Weighted sum
        loss = transl_loss * self.weights.get("transl", 1.0)

        loss_dict = {
            "transl": transl_loss,
        }

        return loss, loss_dict

    def global_orient_loss(
        self,
        pred_orient_w: torch.Tensor,
        gt_orient_w: torch.Tensor,
        Rt: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict]:
        """Compute camera-aware global orientation loss.

        Transforms world-space orientation to camera-space and computes loss
        per-camera, then averages across cameras.

        Args:
            pred_orient_w: (P, L, 6) - Predicted global orient (6D rotation) in world
            gt_orient_w: (P, L, 6) - GT global orient (6D rotation) in world
            Rt: (P, L, C, 3, 4) - Camera extrinsic matrices
            mask: (P, L, C) - Optional boolean mask for valid cameras/frames

        Returns:
            loss: Weighted orientation loss
            loss_dict: Dictionary with individual loss values
        """
        P, L, C = Rt.shape[:3]

        # Convert 6D rotation to rotation matrices
        # (P, L, 6) -> (P, L, 3, 3)
        pred_R_w = rotation_6d_to_matrix(pred_orient_w)
        gt_R_w = rotation_6d_to_matrix(gt_orient_w)

        # Get world-to-camera rotation from extrinsics
        # Rt: [R|t] where p_c = R @ p_w + t
        R_w2c = Rt[..., :3, :3]  # (P, L, C, 3, 3)

        # Transform world orientations to camera coordinates
        # R_c = R_w2c @ R_w
        # Expand R_w for camera dimension
        pred_R_w_expanded = pred_R_w.unsqueeze(2)  # (P, L, 1, 3, 3)
        gt_R_w_expanded = gt_R_w.unsqueeze(2)  # (P, L, 1, 3, 3)

        # (P, L, C, 3, 3) @ (P, L, 1, 3, 3) -> (P, L, C, 3, 3)
        pred_R_c = einsum(R_w2c, pred_R_w_expanded, "... i j, ... j k -> ... i k")
        gt_R_c = einsum(R_w2c, gt_R_w_expanded, "... i j, ... j k -> ... i k")

        # Compute loss based on rotation representation
        if self.rot_rep == "rotmat":
            # Direct rotation matrix loss
            orient_loss_c = self._apply_mask(self.loss_fn(pred_R_c, gt_R_c), mask)
        elif self.rot_rep == "6d":
            # Convert to 6D representation
            pred_6d_c = matrix_to_rotation_6d(pred_R_c)
            gt_6d_c = matrix_to_rotation_6d(gt_R_c)
            orient_loss_c = self._apply_mask(self.loss_fn(pred_6d_c, gt_6d_c), mask)

        # Also compute world-space loss for reference
        # (requires deriving temporal mask from camera mask (P, L, C) -> (P, L))
        temporal_mask = mask.any(dim=-1) if mask is not None else None
        if self.rot_rep == "rotmat":
            orient_loss_w = self._apply_mask(
                self.loss_fn(pred_R_w, gt_R_w), temporal_mask
            )
        elif self.rot_rep == "6d":
            pred_6d_w = matrix_to_rotation_6d(pred_R_w)
            gt_6d_w = matrix_to_rotation_6d(gt_R_w)
            orient_loss_w = self._apply_mask(
                self.loss_fn(pred_6d_w, gt_6d_w), temporal_mask
            )

        # Weighted combination
        loss = orient_loss_w * self.weights.get(
            "global_orient_w", 0.0
        ) + orient_loss_c * self.weights.get("global_orient_c", 1.0)

        loss_dict = {
            "global_orient_w": orient_loss_w,
            "global_orient_c": orient_loss_c,
        }

        return loss, loss_dict

    def verts_joints_loss(
        self,
        preds: dict,
        targets: dict,
        Rt: torch.Tensor,
        K: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict]:
        """Compute loss on output geometry (vertices and joints).

        Runs forward kinematics via the SMPLX model and supervises in
        world coordinates, root-aligned camera coordinates, and 2D projections.

        Args:
            preds: Predicted SMPLX parameters (6D rotation format).
            targets: Ground truth SMPLX parameters (axis-angle format).
            Rt: (P, L, C, 3, 4) - Camera extrinsic matrices.
            K: (P, L, C, 3, 3) - Camera intrinsic matrices.
            mask: (P, L, C) - Optional boolean mask for valid cameras/frames.

        Returns:
            loss: Weighted geometry loss.
            loss_dict: Dictionary with individual loss values.
        """
        # Convert predictions from 6D to axis-angle for SMPLX forward pass
        pred_pose_6d = preds["pose"]  # (P, L, 54, 6)
        pred_pose_aa = matrix_to_axis_angle(rotation_6d_to_matrix(pred_pose_6d))
        pred_global_orient = pred_pose_aa[:, :, 0, :]  # (P, L, 3)
        # SmplxLite expects only 21 body joints (indices 1-21), not hands/eyes/jaw
        pred_body_pose = pred_pose_aa[:, :, 1:22, :].reshape(
            *pred_pose_aa.shape[:2], -1
        )  # (P, L, 63)

        # preds["betas"] has shape (..., P, 10). We need to expand it to (..., P, L, 10)
        # by inserting an L dimension before the last
        betas = (
            preds["betas"]
            .unsqueeze(-2)
            .expand(*preds["betas"].shape[:-1], pred_body_pose.shape[-2], 10)
        )

        pred_verts_w, pred_joints_w = self.smplx(
            body_pose=pred_body_pose,
            betas=betas,
            global_orient=pred_global_orient,
            transl=preds["transl"],
        )

        with torch.no_grad():
            gt_verts_w, gt_joints_w = self.smplx(
                body_pose=targets["body_pose"],
                betas=targets["betas"],
                global_orient=targets["global_orient"],
                transl=targets["transl"],
            )

        # --- World-space root-aligned losses ---
        temporal_mask = mask.any(dim=-1) if mask is not None else None

        # Pelvis = joint 0 in SMPLX ordering
        pred_root_w = pred_joints_w[..., [0], :]
        gt_root_w = gt_joints_w[..., [0], :]

        verts_w_loss = self._apply_mask(
            self.loss_fn(pred_verts_w - pred_root_w, gt_verts_w - gt_root_w),
            temporal_mask,
        )
        joints_w_loss = self._apply_mask(
            self.loss_fn(pred_joints_w - pred_root_w, gt_joints_w - gt_root_w),
            temporal_mask,
        )

        # --- Camera-space root-aligned losses ---
        Rt = Rt.to(pred_verts_w.device)
        K = K.to(pred_verts_w.device)
        P, L, C = Rt.shape[:3]

        pred_verts_c = world_to_camera(
            pred_verts_w.unsqueeze(-3).expand(P, L, C, -1, -1), Rt
        )
        gt_verts_c = world_to_camera(
            gt_verts_w.unsqueeze(-3).expand(P, L, C, -1, -1), Rt
        )
        pred_joints_c = world_to_camera(
            pred_joints_w.unsqueeze(-3).expand(P, L, C, -1, -1), Rt
        )
        gt_joints_c = world_to_camera(
            gt_joints_w.unsqueeze(-3).expand(P, L, C, -1, -1), Rt
        )

        # Pelvis = joint 0 in SMPLX ordering
        pred_root_c = pred_joints_c[..., [0], :]
        gt_root_c = gt_joints_c[..., [0], :]

        ra_verts_c_loss = self._apply_mask(
            self.loss_fn(pred_verts_c - pred_root_c, gt_verts_c - gt_root_c), mask
        )
        ra_joints_c_loss = self._apply_mask(
            self.loss_fn(pred_joints_c - pred_root_c, gt_joints_c - gt_root_c), mask
        )

        # --- 2D reprojection losses ---
        z_threshold = 0.1
        verts_z_mask = gt_verts_c[..., 2] > z_threshold
        joints_z_mask = gt_joints_c[..., 2] > z_threshold

        # Combine z_mask with the general camera sequence mask
        if mask is not None:
            verts_z_mask = verts_z_mask & mask.unsqueeze(-1)
            joints_z_mask = joints_z_mask & mask.unsqueeze(-1)

        # Clamp z to avoid division by zero (gradient-safe, no in-place ops)
        pred_verts_c_clamped = torch.cat(
            [pred_verts_c[..., :2], pred_verts_c[..., 2:3].clamp(min=z_threshold)],
            dim=-1,
        )
        gt_verts_c_clamped = torch.cat(
            [gt_verts_c[..., :2], gt_verts_c[..., 2:3].clamp(min=z_threshold)], dim=-1
        )
        pred_joints_c_clamped = torch.cat(
            [pred_joints_c[..., :2], pred_joints_c[..., 2:3].clamp(min=z_threshold)],
            dim=-1,
        )
        gt_joints_c_clamped = torch.cat(
            [gt_joints_c[..., :2], gt_joints_c[..., 2:3].clamp(min=z_threshold)],
            dim=-1,
        )

        pred_verts_2d = camera_to_2d(pred_verts_c_clamped, K)
        gt_verts_2d = camera_to_2d(gt_verts_c_clamped, K)
        pred_joints_2d = camera_to_2d(pred_joints_c_clamped, K)
        gt_joints_2d = camera_to_2d(gt_joints_c_clamped, K)

        # Normalize to [0, 1] by image size (from intrinsics: 2*cx ≈ width, 2*cy ≈ height)
        img_width = K[..., 0, 2] * 2  # (..., C)
        img_height = K[..., 1, 2] * 2  # (..., C)
        img_size = torch.stack([img_width, img_height], dim=-1)[
            ..., None, :
        ]  # (..., C, 1, 2)

        pred_verts_2d_norm = pred_verts_2d / img_size
        gt_verts_2d_norm = gt_verts_2d / img_size
        pred_joints_2d_norm = pred_joints_2d / img_size
        gt_joints_2d_norm = gt_joints_2d / img_size

        verts_2d_loss_tensor = self.loss_fn(pred_verts_2d_norm, gt_verts_2d_norm)
        joints_2d_loss_tensor = self.loss_fn(pred_joints_2d_norm, gt_joints_2d_norm)

        # In 2D losses we use the specific depth mask instead of standard uniform mask
        verts_2d_loss = self._apply_mask(verts_2d_loss_tensor, verts_z_mask)
        joints_2d_loss = self._apply_mask(joints_2d_loss_tensor, joints_z_mask)

        # --- Aggregate ---
        loss_dict = {
            "verts_w": verts_w_loss,
            "joints_w": joints_w_loss,
            "ra_verts_c": ra_verts_c_loss,
            "ra_joints_c": ra_joints_c_loss,
            "verts_2d": verts_2d_loss,
            "joints_2d": joints_2d_loss,
        }

        loss = sum(v * self.weights.get(k, 0.0) for k, v in loss_dict.items())

        return loss, loss_dict

    def forward(
        self,
        preds: dict,
        targets: dict,
        Rt: torch.Tensor,
        K: torch.Tensor = None,
        mask: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict]:
        """Compute total SMPL-X parameter loss.

        Args:
            preds: Dictionary with predicted parameters:
                - "pose": (P, L, 54, 6) - Full pose (global_orient + body) in 6D rotation
                - "betas": (P, 10) - Shape parameters
                - "expression": (P, L, 10) - Expression parameters
                - "global_orient": (P, L, 6) - Global orient in 6D rotation (world)
            targets: Dictionary with ground truth parameters (same structure)
            Rt: (P, L, C, 3, 4) - Camera extrinsic matrices
            K: (P, L, C, 3, 3) - Camera intrinsic matrices (required for verts/joints loss)
            mask: (P, L, C) - Optional boolean mask separating valid and padded sequence elements

        Returns:
            loss: Total weighted loss
            loss_dict: Dictionary with all individual loss components
        """
        total_loss = 0.0
        total_loss_dict = {}

        # Derive a temporal mask shape (P, L) for components that are frame-independent
        temporal_mask = mask.any(dim=-1) if mask is not None else None

        # 1. Full Pose Loss
        P, L = targets["global_orient"].shape[:2]
        target_pose = torch.cat(
            [
                targets["global_orient"].reshape(P, L, 1, 3),
                targets["body_pose"].reshape(P, L, -1, 3),
                targets["left_hand_pose"],
                targets["right_hand_pose"],
                targets["leye_pose"],
                targets["reye_pose"],
                targets["jaw_pose"],
            ],
            dim=-2,
        )  # (P, L, 55, 3)
        target_pose_6d = matrix_to_rotation_6d(axis_angle_to_matrix(target_pose))

        pose_loss, pose_dict = self.pose_loss(
            preds["pose"],
            target_pose_6d,
            mask=temporal_mask,
        )
        total_loss += pose_loss
        total_loss_dict.update(pose_dict)

        # 2. Shape and Expression Loss
        shape_expr_loss, shape_expr_dict = self.shape_expression_loss(
            preds["betas"],
            targets["betas"],
            preds["expression"],
            targets["expression"],
            mask=temporal_mask,
        )
        total_loss += shape_expr_loss
        total_loss_dict.update(shape_expr_dict)

        # 3. Global Orientation Loss (Camera-aware)
        gt_orient_6d = matrix_to_rotation_6d(
            axis_angle_to_matrix(targets["global_orient"])
        )

        orient_loss, orient_dict = self.global_orient_loss(
            preds["global_orient"],
            gt_orient_6d,
            Rt,
            mask=mask,
        )
        total_loss += orient_loss
        total_loss_dict.update(orient_dict)

        # 4. Translation Loss
        transl_loss, transl_dict = self.transl_loss(
            preds["transl"],
            targets["transl"],
            mask=temporal_mask,
        )
        total_loss += transl_loss
        total_loss_dict.update(transl_dict)

        # 5. Vertices and Joints Loss (geometry supervision)
        if self.smplx is not None and K is not None:
            vj_loss, vj_dict = self.verts_joints_loss(preds, targets, Rt, K, mask=mask)
            total_loss += vj_loss
            total_loss_dict.update(vj_dict)

        return total_loss, total_loss_dict


# Example usage and weight configuration
def get_default_weights() -> dict:
    """Get default loss weights for SMPL-X parameters.

    Returns:
        Dictionary with default weight values
    """
    return {
        "body_pose": 1.0,
        "betas": 0.5,
        "expression": 0.5,
        "global_orient_w": 0.0,
        "global_orient_c": 1.0,
        "transl": 2.0,
        "verts_w": 50.0,
        "joints_w": 0.0,
        "ra_verts_c": 500.0,
        "ra_joints_c": 500.0,
        "verts_2d": 0.0,
        "joints_2d": 0.0,
    }

"""SMPL-X parameter loss for multi-view human mesh recovery."""

from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from einops import einsum
from pytorch3d.transforms import (
    rotation_6d_to_matrix,
    matrix_to_rotation_6d,
    matrix_to_axis_angle,
    axis_angle_to_matrix,
)

from src.utils.bbx import transl_to_weak_cam
from src.utils.postprocess.interpen import interpenetration_loss as _interpen_loss
from src.utils.postprocess.fk import fk_world_verts as _fk_world_verts

_FILES = Path(__file__).parent / "utils/files"
_SDF_VERT_IDS_PATH = str(_FILES / "smplx_sdf_vert_ids.npy")
_SDF_FACE_PATH     = str(_FILES / "smplx_sdf_faces_local.npy")


def _transl_world_to_camera(transl_w: torch.Tensor, Rt: torch.Tensor) -> torch.Tensor:
    """Transform (P, L, 3) world translation to (P, L, C, 3) camera-space, in FP32."""
    with torch.cuda.amp.autocast(enabled=False):
        t_exp = transl_w.float().unsqueeze(2).unsqueeze(3)  # (P, L, 1, 1, 3)
        return world_to_camera(t_exp, Rt.float()).squeeze(3)  # (P, L, C, 3)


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
        interpen_start_epoch: int = 30,
    ):
        super().__init__()
        self.weights = weights
        self.smplx = smplx
        self.rot_rep = rot_rep
        self.interpen_start_epoch = interpen_start_epoch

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

        # Zero out non-finite loss values before masking: inf*0=NaN, but 0*0=0.
        # This handles both inf from FP16 overflow and NaN from inf-inf operations.
        loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)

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

        loss = pose_loss * self.weights.get("pose", 1.0)
        loss_dict = {"pose": pose_loss}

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

    def temporal_smooth_loss(
        self,
        pred_transl_w: torch.Tensor,
        pred_pose_6d: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict]:
        """Translation velocity+acceleration and SO(3) geodesic pose smoothness.

        Args:
            pred_transl_w: (P, L, 3) world-space translation.
            pred_pose_6d:  (P, L, 54, 6) full pose in 6D rotation (joints 1-21 used).
            mask:          (P, L) boolean mask for valid frames.

        Returns:
            loss: Weighted sum of smooth_transl and smooth_pose.
            loss_dict: {"smooth_transl": ..., "smooth_pose": ...}
        """
        P, L = pred_transl_w.shape[:2]
        device = pred_transl_w.device
        m = mask if mask is not None else pred_transl_w.new_ones(P, L, dtype=torch.bool)

        # --- Translation smoothness: velocity + acceleration ---
        smooth_transl = pred_transl_w.new_zeros(1).squeeze()
        if L > 1:
            m1 = m[:, :-1] & m[:, 1:]                                  # (P, L-1)
            vel = pred_transl_w[:, 1:] - pred_transl_w[:, :-1]
            smooth_transl = (vel.pow(2).sum(-1) * m1).sum() / m1.sum().clamp(min=1)
        if L > 2:
            m2 = m[:, :-2] & m[:, 1:-1] & m[:, 2:]                    # (P, L-2)
            acc = pred_transl_w[:, 2:] + pred_transl_w[:, :-2] - 2 * pred_transl_w[:, 1:-1]
            smooth_transl = smooth_transl + (acc.pow(2).sum(-1) * m2).sum() / m2.sum().clamp(min=1)

        # --- Pose smoothness: SO(3) geodesic velocity on body joints 1-21 ---
        smooth_pose = pred_transl_w.new_zeros(1).squeeze()
        if L > 1:
            body_6d = pred_pose_6d[:, :, 1:22]                         # (P, L, 21, 6)
            rotmat = rotation_6d_to_matrix(body_6d)                     # (P, L, 21, 3, 3)

            def _geo_vel(d: int) -> torch.Tensor:
                md = (m[:, :-d] & m[:, d:]).unsqueeze(-1)               # (P, L-d, 1)
                diff = rotmat[:, :-d] @ rotmat[:, d:].transpose(-1, -2) # (P, L-d, 21, 3, 3)
                I = torch.eye(3, device=device)
                frob = torch.linalg.matrix_norm(diff - I, ord="fro")    # (P, L-d, 21)
                return (frob * md).sum() / (md.sum() * 21).clamp(min=1)

            smooth_pose = _geo_vel(1)
            if L > 3:
                smooth_pose = smooth_pose + 5.0 * _geo_vel(3)

        w_transl = self.weights.get("smooth_transl", 0.0)
        w_pose   = self.weights.get("smooth_pose",   0.0)
        loss = w_transl * smooth_transl + w_pose * smooth_pose
        return loss, {"smooth_transl": smooth_transl, "smooth_pose": smooth_pose}

    def transl_loss(
        self,
        pred_transl_w: torch.Tensor,
        gt_transl_w: torch.Tensor,
        Rt: torch.Tensor,
        mask: torch.Tensor = None,
        pred_transl_cam: torch.Tensor = None,
        bbx_xys: torch.Tensor = None,
        K: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict]:
        """Compute translation loss in world and camera coordinates.

        Args:
            pred_transl_w: (P, L, 3) - Predicted translation in world
            gt_transl_w: (P, L, 3) - GT translation in world
            Rt: (P, L, C, 3, 4) - Camera extrinsic matrices
            mask: (P, L, C) - Optional boolean mask for valid cameras/frames
            pred_transl_cam: (P, L, C, 3) - Optional per-view camera-space predictions
            bbx_xys: (P, L, C, 3) - Optional bounding boxes for validity masking
            K: (P, L, C, 3, 3) - Optional camera intrinsics for validity masking

        Returns:
            loss: Weighted translation loss
            loss_dict: Dictionary with individual loss values
        """
        P, L, C = Rt.shape[:3]

        # --- World-space loss ---
        temporal_mask = mask.any(dim=-1) if mask is not None else None
        pred_w_finite = torch.isfinite(pred_transl_w).all(dim=-1)  # (P, L)
        temporal_mask = (temporal_mask & pred_w_finite) if temporal_mask is not None else pred_w_finite
        # Replace non-finite preds with GT so MSE=0 at masked positions (avoids inf in autograd graph)
        pred_transl_w_safe = torch.where(
            pred_w_finite.unsqueeze(-1), pred_transl_w, gt_transl_w
        )
        transl_loss_w = self._apply_mask(
            self.loss_fn(pred_transl_w_safe, gt_transl_w), temporal_mask
        )

        # --- Camera-space loss ---
        gt_transl_c = _transl_world_to_camera(gt_transl_w, Rt)  # (P, L, C, 3)

        # Apply validity masking if camera parameters provided (match weak_cam_loss masking)
        # Also check that both GT and pred camera translations are finite
        gt_c_finite = torch.isfinite(gt_transl_c).all(dim=-1)  # (P, L, C)
        combined_mask = mask & gt_c_finite if mask is not None else gt_c_finite
        if bbx_xys is not None and K is not None:
            gt_cam = transl_to_weak_cam(gt_transl_c, bbx_xys.float(), K.float())
            valid_mask = (
                (gt_transl_c[..., 2] > 0.3)  # z > 0.3m
                & (gt_cam[..., 0] > 0.3)     # s > 0.3
                & (gt_cam[..., 0] < 5.0)     # s < 5.0
                & (gt_cam[..., 1] > -8.0) & (gt_cam[..., 1] < 3.0)  # tx in [-8, 3]
                & (gt_cam[..., 2] > -6.0) & (gt_cam[..., 2] < 3.0)  # ty in [-6, 3]
                & (bbx_xys[..., 2] > 0)  # valid bounding box
            )
            combined_mask = combined_mask & valid_mask

        if pred_transl_cam is not None:
            # Mask pred too: replace non-finite with GT so MSE=0 at bad positions
            pred_c_finite = torch.isfinite(pred_transl_cam).all(dim=-1)  # (P, L, C)
            combined_mask = combined_mask & pred_c_finite
            # Replace masked positions with safe values so MSE=0 there (clean autograd graph)
            pred_transl_cam_safe = torch.where(
                combined_mask.unsqueeze(-1), pred_transl_cam, gt_transl_c
            )
            gt_transl_c_safe = torch.where(
                combined_mask.unsqueeze(-1), gt_transl_c, torch.zeros_like(gt_transl_c)
            )
            transl_loss_c = self._apply_mask(
                self.loss_fn(pred_transl_cam_safe, gt_transl_c_safe), combined_mask
            )
        else:
            # Fallback: transform averaged world prediction to each camera
            pred_transl_w_exp = pred_transl_w_safe.unsqueeze(2).unsqueeze(3)
            pred_transl_c = world_to_camera(pred_transl_w_exp, Rt).squeeze(3)
            pred_c_finite = torch.isfinite(pred_transl_c).all(dim=-1)
            combined_mask = combined_mask & pred_c_finite
            transl_loss_c = self._apply_mask(
                self.loss_fn(pred_transl_c, gt_transl_c), combined_mask
            )

        # Weighted sum: include both world and camera-space losses
        loss = transl_loss_w * self.weights.get(
            "transl_w", 1.0
        ) + transl_loss_c * self.weights.get("transl_c", 0.0)
        loss_dict = {
            "transl_w": transl_loss_w,
            "transl_c": transl_loss_c,
        }

        return loss, loss_dict

    def weak_cam_loss(
        self,
        pred_weak_cam: torch.Tensor,
        gt_transl_w: torch.Tensor,
        Rt: torch.Tensor,
        bbx_xys: torch.Tensor,
        K: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> tuple[torch.Tensor, dict]:
        """Supervise weak-perspective camera parameters against GT-derived values.

        Follows GVHMR's approach: convert GT translation to camera parameters,
        then supervise predicted parameters with strict validity masking.

        Args:
            pred_weak_cam: (P, L, C, 3) - Predicted weak-perspective params (s, tx, ty)
            gt_transl_w: (P, L, 3) - GT translation in world coordinates
            Rt: (P, L, C, 3, 4) - Camera extrinsic matrices
            bbx_xys: (P, L, C, 3) - Bounding boxes (cx, cy, size) in pixel space
            K: (P, L, C, 3, 3) - Camera intrinsic matrices
            mask: (P, L, C) - Optional validity mask for frames/cameras

        Returns:
            loss: Weighted weak_cam loss
            loss_dict: Dictionary with weak_cam loss value
        """
        # Convert GT world translation to camera-space, then to weak-perspective params
        gt_transl_c = _transl_world_to_camera(gt_transl_w, Rt)  # (P, L, C, 3)
        with torch.cuda.amp.autocast(enabled=False):
            gt_cam = transl_to_weak_cam(gt_transl_c, bbx_xys.float(), K.float())  # (P, L, C, 3)

        # Filter out cameras where GT is unreasonable
        gt_c_finite = torch.isfinite(gt_transl_c).all(dim=-1)  # (P, L, C)

        # Validity mask: filter physically unreasonable GT values
        valid_mask = (
            gt_c_finite  # GT must be finite (FP16 overflow protection)
            & (gt_transl_c[..., 2] > 0.3)  # person must be in front of camera (z > 0.3m)
            & (gt_cam[..., 0] > 0.1)        # s in [0.1, 5.0]
            & (gt_cam[..., 0] < 5.0)
            & (gt_cam[..., 1] > -4.0)       # tx in [-4, 3]
            & (gt_cam[..., 1] < 3.0)
            & (gt_cam[..., 2] > -4.0)       # ty in [-4, 3]
            & (gt_cam[..., 2] < 3.0)
            & (bbx_xys[..., 2] > 0)         # valid bounding box
        )  # (P, L, C)

        # Combine with sequence/camera validity mask
        combined_mask = (mask & valid_mask) if mask is not None else valid_mask

        # Compute MSE loss on camera parameters
        # Replace masked positions in both pred and GT to avoid inf in autograd graph
        pred_safe = torch.where(combined_mask.unsqueeze(-1), pred_weak_cam, torch.zeros_like(pred_weak_cam))
        gt_cam_safe = torch.where(combined_mask.unsqueeze(-1), gt_cam, torch.zeros_like(gt_cam))
        weak_cam_loss_val = self._apply_mask(
            self.loss_fn(pred_safe, gt_cam_safe), combined_mask
        )

        loss = weak_cam_loss_val * self.weights.get("weak_cam", 0.0)
        loss_dict = {"weak_cam": weak_cam_loss_val}

        return loss, loss_dict, valid_mask

    def verts_joints_loss(
        self,
        preds: dict,
        targets: dict,
        Rt: torch.Tensor,
        K: torch.Tensor,
        mask: torch.Tensor = None,
        reproj_mask: torch.Tensor = None,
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

        # Detect non-finite predicted translation; sanitize before SMPLX call to
        # prevent +inf - +inf = NaN in root-alignment operations.
        pred_transl = preds["transl"]
        pred_finite_mask = torch.isfinite(pred_transl).all(dim=-1)  # (P, L)
        pred_transl_safe = torch.where(
            pred_finite_mask.unsqueeze(-1), pred_transl, torch.zeros_like(pred_transl)
        )

        pred_verts_w, pred_joints_w = self.smplx(
            body_pose=pred_body_pose,
            betas=betas,
            global_orient=pred_global_orient,
            transl=pred_transl_safe,
        )

        with torch.no_grad():
            gt_verts_w, gt_joints_w = self.smplx(
                body_pose=targets["body_pose"],
                betas=targets["betas"],
                global_orient=targets["global_orient"],
                transl=targets["transl"],
            )

        # --- Contact loss (computed here to reuse gt_joints_w) ---
        contact_loss = torch.zeros(1, device=pred_verts_w.device, dtype=pred_verts_w.dtype).squeeze()
        if "static_conf_logits" in preds and self.weights.get("contact", 0.0) > 0.0:
            from src.utils.postprocess import get_static_joint_mask
            import torch.nn.functional as F
            _contact_joint_ids = [7, 10, 8, 11, 20, 21]
            gt_contact_j3d = gt_joints_w[:, :, _contact_joint_ids]          # (P, L, 6, 3)
            static_gt = get_static_joint_mask(gt_contact_j3d, vel_thr=0.25, repeat_last=True)  # (P, L, 6)
            temporal_mask_contact = mask.any(dim=-1) if mask is not None else None
            temporal_mask_contact = (temporal_mask_contact & pred_finite_mask) if temporal_mask_contact is not None else pred_finite_mask
            pred_logits = preds["static_conf_logits"].float()                # (P, L, 6)
            if temporal_mask_contact is not None:
                contact_loss = F.binary_cross_entropy_with_logits(
                    pred_logits[temporal_mask_contact],
                    static_gt.float()[temporal_mask_contact],
                )
            else:
                contact_loss = F.binary_cross_entropy_with_logits(pred_logits, static_gt.float())

        # --- World-space root-aligned losses ---
        temporal_mask = mask.any(dim=-1) if mask is not None else None
        temporal_mask = (temporal_mask & pred_finite_mask) if temporal_mask is not None else pred_finite_mask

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
        pred_finite_mask_c = pred_finite_mask.unsqueeze(-1).expand(P, L, C)
        mask = (mask & pred_finite_mask_c) if mask is not None else pred_finite_mask_c

        # Compute camera-space in FP32 to avoid FP16 overflow from large extrinsics
        with torch.cuda.amp.autocast(enabled=False):
            Rt_f32 = Rt.float()
            pred_verts_c = world_to_camera(
                pred_verts_w.float().unsqueeze(-3).expand(P, L, C, -1, -1), Rt_f32
            )
            gt_verts_c = world_to_camera(
                gt_verts_w.float().unsqueeze(-3).expand(P, L, C, -1, -1), Rt_f32
            )
            pred_joints_c = world_to_camera(
                pred_joints_w.float().unsqueeze(-3).expand(P, L, C, -1, -1), Rt_f32
            )
            gt_joints_c = world_to_camera(
                gt_joints_w.float().unsqueeze(-3).expand(P, L, C, -1, -1), Rt_f32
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

        # --- 2D reprojection losses (keep in FP32 to match camera-space tensors) ---
        with torch.cuda.amp.autocast(enabled=False):
            K_f32 = K.float()
            reproj_z_thr = 0.3

            # Clamp z to avoid division by zero; behind-camera points are already
            # excluded by verts_z_mask / joints_z_mask below.
            pred_verts_c_z = pred_verts_c[..., 2:3].clamp(min=reproj_z_thr)
            gt_verts_c_z = gt_verts_c[..., 2:3].clamp(min=reproj_z_thr)
            pred_joints_c_z = pred_joints_c[..., 2:3].clamp(min=reproj_z_thr)
            gt_joints_c_z = gt_joints_c[..., 2:3].clamp(min=reproj_z_thr)

            pred_verts_c_clamped = torch.cat([pred_verts_c[..., :2], pred_verts_c_z], dim=-1)
            gt_verts_c_clamped = torch.cat([gt_verts_c[..., :2], gt_verts_c_z], dim=-1)
            pred_joints_c_clamped = torch.cat([pred_joints_c[..., :2], pred_joints_c_z], dim=-1)
            gt_joints_c_clamped = torch.cat([gt_joints_c[..., :2], gt_joints_c_z], dim=-1)

            pred_verts_2d = camera_to_2d(pred_verts_c_clamped, K_f32)
            gt_verts_2d = camera_to_2d(gt_verts_c_clamped, K_f32)
            pred_joints_2d = camera_to_2d(pred_joints_c_clamped, K_f32)
            gt_joints_2d = camera_to_2d(gt_joints_c_clamped, K_f32)

            # Normalize to [0, 1] by image size (from intrinsics: 2*cx ≈ width, 2*cy ≈ height)
            img_width = K_f32[..., 0, 2] * 2  # (..., C)
            img_height = K_f32[..., 1, 2] * 2  # (..., C)
            img_size = torch.stack([img_width, img_height], dim=-1)[..., None, :]  # (..., C, 1, 2)

            pred_verts_2d_norm = pred_verts_2d / img_size
            gt_verts_2d_norm = gt_verts_2d / img_size
            pred_joints_2d_norm = pred_joints_2d / img_size
            gt_joints_2d_norm = gt_joints_2d / img_size

            # Create a robust visibility mask
            # 1. Depth mask: GT and Pred must be sufficiently in front of the camera
            verts_z_mask = (gt_verts_c[..., 2] > reproj_z_thr) & (pred_verts_c[..., 2] > reproj_z_thr)
            joints_z_mask = (gt_joints_c[..., 2] > reproj_z_thr) & (pred_joints_c[..., 2] > reproj_z_thr)

            # 2. Frame mask: Only supervise joints that are within the image frame in GT
            verts_in_frame = (gt_verts_2d_norm[..., 0] > 0.0) & (gt_verts_2d_norm[..., 0] < 1.0) & \
                             (gt_verts_2d_norm[..., 1] > 0.0) & (gt_verts_2d_norm[..., 1] < 1.0)
            joints_in_frame = (gt_joints_2d_norm[..., 0] > 0.0) & (gt_joints_2d_norm[..., 0] < 1.0) & \
                              (gt_joints_2d_norm[..., 1] > 0.0) & (gt_joints_2d_norm[..., 1] < 1.0)

            final_verts_mask = verts_z_mask & verts_in_frame
            final_joints_mask = joints_z_mask & joints_in_frame

            # 3. Sequence mask: Combine with general camera/frame validity mask
            if mask is not None:
                final_verts_mask = final_verts_mask & mask.unsqueeze(-1)
                final_joints_mask = final_joints_mask & mask.unsqueeze(-1)

            # 4. Weak-cam validity mask: exclude cameras where weak-perspective is unreliable
            if reproj_mask is not None:
                final_verts_mask = final_verts_mask & reproj_mask.unsqueeze(-1)
                final_joints_mask = final_joints_mask & reproj_mask.unsqueeze(-1)

            verts_2d_loss_tensor = self.loss_fn(pred_verts_2d_norm, gt_verts_2d_norm)
            joints_2d_loss_tensor = self.loss_fn(pred_joints_2d_norm, gt_joints_2d_norm)

            # Apply the final masks
            verts_2d_loss = self._apply_mask(verts_2d_loss_tensor, final_verts_mask)
            joints_2d_loss = self._apply_mask(joints_2d_loss_tensor, final_joints_mask)

        # --- Aggregate ---
        loss_dict = {
            "verts_w": verts_w_loss,
            "joints_w": joints_w_loss,
            "ra_verts_c": ra_verts_c_loss,
            "ra_joints_c": ra_joints_c_loss,
            "verts_2d": verts_2d_loss,
            "joints_2d": joints_2d_loss,
            "contact": contact_loss,
        }

        loss = sum(v * self.weights.get(k, 0.0) for k, v in loss_dict.items())

        return loss, loss_dict, pred_verts_w

    def forward(
        self,
        preds: dict,
        targets: dict,
        Rt: torch.Tensor,
        K: torch.Tensor = None,
        mask: torch.Tensor = None,
        bbx_xys: torch.Tensor = None,
        scene_ptr=None,
        epoch: int = 0,
    ) -> tuple[torch.Tensor, dict]:
        """Compute total SMPL-X parameter loss.

        Args:
            preds: Dictionary with predicted parameters:
                - "pose": (P, L, 54, 6) - Full pose (global_orient + body) in 6D rotation
                - "betas": (P, 10) - Shape parameters
                - "expression": (P, L, 10) - Expression parameters
                - "global_orient": (P, L, 6) - Global orient in 6D rotation (world)
                - "weak_cam": (P, L, C, 3) - Optional weak-perspective camera params
            targets: Dictionary with ground truth parameters (same structure)
            Rt: (P, L, C, 3, 4) - Camera extrinsic matrices
            K: (P, L, C, 3, 3) - Camera intrinsic matrices (required for verts/joints loss)
            mask: (P, L, C) - Optional boolean mask separating valid and padded sequence elements
            bbx_xys: (P, L, C, 3) - Optional bounding boxes for weak_cam loss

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
                targets["global_orient"].reshape(P, L, -1, 3),
                targets["body_pose"].reshape(P, L, -1, 3),
                targets["left_hand_pose"].reshape(P, L, -1, 3),
                targets["right_hand_pose"].reshape(P, L, -1, 3),
                targets["leye_pose"].reshape(P, L, -1, 3),
                targets["reye_pose"].reshape(P, L, -1, 3),
                targets["jaw_pose"].reshape(P, L, -1, 3),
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

        # 3. Translation Loss
        transl_loss, transl_dict = self.transl_loss(
            preds["transl"],
            targets["transl"],
            Rt=Rt,
            mask=mask,
            pred_transl_cam=preds.get("transl_c"),
            bbx_xys=bbx_xys,
            K=K,
        )
        total_loss += transl_loss
        total_loss_dict.update(transl_dict)

        # 4. Weak-perspective Camera Parameter Loss (if available)
        reproj_mask = None
        if "weak_cam" in preds and bbx_xys is not None:
            weak_cam_loss, weak_cam_dict, reproj_mask = self.weak_cam_loss(
                preds["weak_cam"],
                targets["transl"],
                Rt=Rt,
                bbx_xys=bbx_xys,
                K=K,
                mask=mask,
            )
            total_loss += weak_cam_loss
            total_loss_dict.update(weak_cam_dict)

        # 5. Vertices and Joints Loss
        pred_verts_w = None
        if self.smplx is not None and K is not None:
            vj_loss, vj_dict, pred_verts_w = self.verts_joints_loss(preds, targets, Rt, K, mask=mask, reproj_mask=reproj_mask)
            total_loss += vj_loss
            total_loss_dict.update(vj_dict)

        # 6. Temporal smoothness (translation + pose)
        temporal_mask = mask.any(dim=-1) if mask is not None else None
        smooth_loss, smooth_dict = self.temporal_smooth_loss(
            preds["transl"], preds["pose"], mask=temporal_mask
        )
        total_loss += smooth_loss
        total_loss_dict.update(smooth_dict)

        # 7. SDF inter-person interpenetration
        # Check first scene size — batches are homogeneous (all single or all multi-person).
        is_multi_person = scene_ptr is not None and (int(scene_ptr[1]) - int(scene_ptr[0])) >= 2
        if self.weights.get("interpen", 0.0) > 0.0 and is_multi_person and epoch >= self.interpen_start_epoch:
            # self.smplx uses 437 verts — run a separate FK pass for the 2621-vert SDF mesh.
            pose_aa = matrix_to_axis_angle(rotation_6d_to_matrix(preds["pose"]))  # (P, L, 54, 3)
            sdf_params = {
                "body_pose":    pose_aa[:, :, 1:22].reshape(*pose_aa.shape[:2], 63),
                "betas":        preds["betas"],
                "global_orient": pose_aa[:, :, 0],
                "transl":       preds["transl"],
            }
            sdf_verts = _fk_world_verts(sdf_params, vert_ids_path=_SDF_VERT_IDS_PATH)  # (P, L, 2621, 3)
            interpen = _interpen_loss(sdf_verts, scene_ptr, face_idx_path=_SDF_FACE_PATH)
            total_loss += self.weights["interpen"] * interpen
            total_loss_dict["interpen"] = interpen

        return total_loss, total_loss_dict


# Example usage and weight configuration
def get_default_weights() -> dict:
    """Get default loss weights for SMPL-X parameters.

    Returns:
        Dictionary with default weight values
    """
    return {
        "pose": 1.0,
        "betas": 0.5,
        "expression": 0.5,
        "global_orient_w": 1.0,
        "global_orient_c": 1.0,
        "transl_w": 1.0,
        "transl_c": 0.0,
        "verts_w": 50.0,
        "joints_w": 0.0,
        "ra_verts_c": 500.0,
        "ra_joints_c": 500.0,
        "verts_2d": 0.0,
        "joints_2d": 0.0,
    }

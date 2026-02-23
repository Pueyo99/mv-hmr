from functools import partial
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum, rearrange
from pytorch3d.transforms import (
    axis_angle_to_matrix,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)


class InterDistanceLoss(nn.Module):
    def __init__(self, weights: dict, smplx: nn.Module):
        super().__init__()
        self.weights = weights
        self.smplx = smplx

    def forward(self, preds: dict, targets: dict, ptr: torch.Tensor):
        loss = 0
        n_seq = ptr.shape[0] - 1

        for i in range(n_seq):
            start = ptr[i].item()
            end = ptr[i + 1].item()

            seq_preds = {k: v[start:end] for k, v in preds.items()}
            seq_targets = {k: v[start:end] for k, v in targets.items()}

            _, pred_joints = self.smplx(**seq_preds)
            _, gt_joints = self.smplx(**seq_targets)

            gt_root = gt_joints[..., 0, :]
            pred_root = pred_joints[..., 0, :]

            gt_root_position = rearrange(gt_root, "p l ... -> l p ...")
            gt_root_distance = gt_root_position.unsqueeze(
                1
            ) - gt_root_position.unsqueeze(2)
            gt_root_distance = torch.linalg.vector_norm(gt_root_distance, dim=-1)

            pred_root_position = rearrange(pred_root, "p l ... -> l p ...")
            pred_root_distance = pred_root_position.unsqueeze(
                1
            ) - pred_root_position.unsqueeze(2)
            pred_root_distance = torch.linalg.vector_norm(pred_root_distance, dim=-1)

            loss += (gt_root_distance - pred_root_distance).abs().mean()

        loss_dict = {"iprd": loss / n_seq}
        loss = (loss / n_seq) * self.weights["iprd"]

        return loss, loss_dict


class TranslationLoss(nn.Module):
    def __init__(self, weights: dict):
        super().__init__()
        self.weights = weights
        self.loss_fn = nn.MSELoss(reduction="mean")

    def forward(
        self,
        pred_transl_w: torch.Tensor,
        gt_transl_w: torch.Tensor,
    ) -> torch.Tensor:
        transl_loss_w = self.loss_fn(pred_transl_w, gt_transl_w)

        loss = transl_loss_w * self.weights["transl_w"]
        loss_dict = {"transl_w": transl_loss_w}

        return loss, loss_dict


class BetasPoseLoss(nn.Module):
    def __init__(self, weights: dict):
        super().__init__()
        self.weights = weights
        self.loss_fn = nn.MSELoss(reduction="mean")

    def forward(
        self,
        pred_betas: torch.Tensor,
        gt_betas: torch.Tensor,
        pred_pose: torch.Tensor,
        gt_pose: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        # Straightforward MSE Losses over SMPL parameters
        betas_loss = self.loss_fn(pred_betas, gt_betas)

        # Body Pose in 6D representation
        P, L, _ = pred_pose.shape
        pred_pose = matrix_to_rotation_6d(
            axis_angle_to_matrix(pred_pose.view(P, L, -1, 3))
        )
        gt_pose = matrix_to_rotation_6d(axis_angle_to_matrix(gt_pose.view(P, L, -1, 3)))

        pose_loss = self.loss_fn(pred_pose, gt_pose)

        loss = betas_loss * self.weights["betas"] + pose_loss * self.weights["pose"]

        loss_dict = {"betas": betas_loss, "pose": pose_loss}

        return loss, loss_dict


class GlobalOrientLoss(nn.Module):
    def __init__(
        self,
        weights: dict,
        rot_rep: Literal["rotmat", "6d"] = "rotmat",
        loss_fn: Literal["mse", "l1"] = "mse",
    ):
        super().__init__()
        self.weights = weights

        self.rot_rep = rot_rep

        if loss_fn == "mse":
            self.loss_fn = partial(F.mse_loss, reduction="mean")
        elif loss_fn == "l1":
            self.loss_fn = partial(F.l1_loss, reduction="mean")

    def forward(
        self, preds_orient_w: torch.Tensor, gt_orient_w: torch.Tensor, Rt: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        # Transform from axis-angle to chosen rotation representation
        preds_orient_w = axis_angle_to_matrix(preds_orient_w)
        gt_orient_w = axis_angle_to_matrix(gt_orient_w)

        if self.rot_rep == "6d":
            preds_orient_w = matrix_to_rotation_6d(preds_orient_w)
            gt_orient_w = matrix_to_rotation_6d(gt_orient_w)

        # Loss on world coordinates
        global_orient_w_loss = self.loss_fn(preds_orient_w, gt_orient_w)

        if self.rot_rep == "6d":
            preds_orient_w = rotation_6d_to_matrix(preds_orient_w)
            gt_orient_w = rotation_6d_to_matrix(gt_orient_w)

        # Transform to camera coordinates
        pred_orient_c = einsum(
            Rt[..., :3, :3], preds_orient_w.unsqueeze(-3), "... i j, ... j k -> ... i k"
        )

        gt_orient_c = einsum(
            Rt[..., :3, :3], gt_orient_w.unsqueeze(-3), "... i j, ... j k -> ... i k"
        )

        if self.rot_rep == "6d":
            pred_orient_c = matrix_to_rotation_6d(pred_orient_c)
            gt_orient_c = matrix_to_rotation_6d(gt_orient_c)

        global_orient_c_loss = self.loss_fn(pred_orient_c, gt_orient_c)

        loss = (
            global_orient_w_loss * self.weights["global_orient_w"]
            + global_orient_c_loss * self.weights["global_orient_c"]
        )

        loss_dict = {
            "global_orient_w": global_orient_w_loss,
            "global_orient_c": global_orient_c_loss,
        }

        return loss, loss_dict


def world_to_camera(points_w: torch.Tensor, Rt: torch.Tensor):
    """
    Transform 3D points from world coordinates to camera coordinates.

    Args:
        points_w (torch.Tensor): 3D points in world coordinates of shape (..., C, N, 3).
        Rt (torch.Tensor): Camera extrinsic matrix of shape (..., C, 3, 4).

    Returns:
        torch.Tensor: 3D points in camera coordinates of shape (..., C, N, 3).
    """
    points_h = torch.cat(
        [points_w, torch.ones(*points_w.shape[:-1], 1, device=points_w.device)], dim=-1
    )  # (..., C, N, 4)

    points_c = einsum(
        Rt, points_h, "... c j i, ... c n i -> ... c n j"
    )  # (..., C, N, 3)

    return points_c


def camera_to_2d(points_c: torch.Tensor, K: torch.Tensor):
    """
    Project 3D points in camera coordinates to 2D pixel coordinates.

    Args:
        points_c (torch.Tensor): 3D points in camera coordinates of shape (..., C, N, 3).
        K (torch.Tensor): Camera intrinsic matrix of shape (..., C, 3, 3).

    Returns:
        torch.Tensor: 2D pixel coordinates of shape (..., C, N, 2).
    """
    # Perspective projection: points_2d = K @ (points_c / z)
    # Divide by z-coordinate for perspective projection
    projected_points = points_c / points_c[..., 2:3]  # (..., C, N, 3)

    # Apply camera intrinsics
    pixels = einsum(K, projected_points, "... c j i, ... c n i -> ... c n j")

    # Return only x, y coordinates (z should be 1 after normalization)
    return pixels[..., :2]  # (..., C, N, 2)


def normalize_2d_to_img_size(pixels: torch.Tensor, img_height: float, img_width: float):
    """
    Normalize pixel coordinates to [0, 1] range based on image dimensions.

    Args:
        pixels (torch.Tensor): Pixel coordinates of shape (..., 2).
        img_height (float): Image height in pixels.
        img_width (float): Image width in pixels.

    Returns:
        torch.Tensor: Normalized coordinates in [0, 1] range.
    """
    normalized = pixels.clone()
    normalized[..., 0] = normalized[..., 0] / img_width
    normalized[..., 1] = normalized[..., 1] / img_height
    return normalized


class VertsJointsLoss(nn.Module):
    def __init__(self, weights: dict, smplx: nn.Module):
        super().__init__()
        self.weights = weights
        self.smplx = smplx
        self.loss_fn = nn.MSELoss(reduction="mean")

    def forward(
        self,
        preds_w: dict,
        gt_w: dict,
        Rt: torch.Tensor,
        K: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        pred_verts_w, pred_joints_w = self.smplx(**preds_w)
        gt_verts_w, gt_joints_w = self.smplx(**gt_w)

        # World Losses
        verts_w_loss = self.loss_fn(pred_verts_w, gt_verts_w)
        joints_w_loss = self.loss_fn(pred_joints_w, gt_joints_w)

        # FIXME: device mismatch
        Rt = Rt.to(pred_verts_w.device)
        K = K.to(pred_verts_w.device)
        # Transform to camera coordinates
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

        pred_root_c = pred_joints_c[..., [11, 12], :].mean(-2, keepdim=True)
        gt_root_c = gt_joints_c[..., [11, 12], :].mean(-2, keepdim=True)

        # Root aligned vertices and joints in camera coordinates
        pred_ra_verts_c = pred_verts_c - pred_root_c
        gt_ra_verts_c = gt_verts_c - gt_root_c

        pred_ra_joints_c = pred_joints_c - pred_root_c
        gt_ra_joints_c = gt_joints_c - gt_root_c

        # Root Aligned Losses
        ra_verts_c_loss = self.loss_fn(pred_ra_verts_c, gt_ra_verts_c)
        ra_joints_c_loss = self.loss_fn(pred_ra_joints_c, gt_ra_joints_c)

        # Project to 2D
        z_threshold = 0.1

        # Create masks for points too close to camera (behind or very close)
        verts_mask = gt_verts_c[..., 2] > z_threshold
        joints_mask = gt_joints_c[..., 2] > z_threshold

        # Clamp z-coordinates to prevent division by zero/near-zero in projection
        # Using torch.cat with clamped z-coordinate (no in-place ops, preserves gradients)
        pred_verts_c_clamped = torch.cat(
            [pred_verts_c[..., :2], pred_verts_c[..., 2:3].clamp(min=z_threshold)],
            dim=-1,
        )
        pred_joints_c_clamped = torch.cat(
            [pred_joints_c[..., :2], pred_joints_c[..., 2:3].clamp(min=z_threshold)],
            dim=-1,
        )

        gt_verts_c_clamped = torch.cat(
            [gt_verts_c[..., :2], gt_verts_c[..., 2:3].clamp(min=z_threshold)], dim=-1
        )
        gt_joints_c_clamped = torch.cat(
            [gt_joints_c[..., :2], gt_joints_c[..., 2:3].clamp(min=z_threshold)], dim=-1
        )

        pred_verts_2d = camera_to_2d(pred_verts_c_clamped, K)
        gt_verts_2d = camera_to_2d(gt_verts_c_clamped, K)

        pred_joints_2d = camera_to_2d(pred_joints_c_clamped, K)
        gt_joints_2d = camera_to_2d(gt_joints_c_clamped, K)

        # Normalize 2D coordinates to [0, 1] range to make loss scale-invariant
        # Extract image dimensions from intrinsics (2*cx ≈ width, 2*cy ≈ height)
        img_width = K[..., 0, 2] * 2  # (..., C)
        img_height = K[..., 1, 2] * 2  # (..., C)
        img_size = torch.stack([img_width, img_height], dim=-1)[
            ..., None, :
        ]  # (..., C, 1, 2)

        # Normalize coordinates by dividing by image dimensions (gradients flow properly)
        pred_verts_2d_norm = pred_verts_2d / img_size
        gt_verts_2d_norm = gt_verts_2d / img_size
        pred_joints_2d_norm = pred_joints_2d / img_size
        gt_joints_2d_norm = gt_joints_2d / img_size

        # 2D Losses - only compute for valid points (far enough from camera)
        # Using normalized coordinates [0, 1] makes the loss comparable to other losses
        verts_2d_loss = (
            F.mse_loss(pred_verts_2d_norm, gt_verts_2d_norm, reduction="none")
            * verts_mask[..., None]
        ).mean()

        joints_2d_loss = (
            F.mse_loss(pred_joints_2d_norm, gt_joints_2d_norm, reduction="none")
            * joints_mask[..., None]
        ).mean()

        loss_dict = {
            "verts_w": verts_w_loss,
            "joints_w": joints_w_loss,
            "ra_verts_c": ra_verts_c_loss,
            "ra_joints_c": ra_joints_c_loss,
            "verts_2d": verts_2d_loss,
            "joints_2d": joints_2d_loss,
        }

        loss = (
            verts_w_loss * self.weights["verts_w"]
            + joints_w_loss * self.weights["joints_w"]
            + ra_verts_c_loss * self.weights["ra_verts_c"]
            + ra_joints_c_loss * self.weights["ra_joints_c"]
            + verts_2d_loss * self.weights["verts_2d"]
            + joints_2d_loss * self.weights["joints_2d"]
        )

        return loss, loss_dict


class HMRLoss(nn.Module):
    def __init__(self, weights: dict, smplx: nn.Module):
        super().__init__()
        self.smplx = smplx
        self.weights = weights

        self.transl_loss = TranslationLoss(weights)
        self.global_orient_loss = GlobalOrientLoss(weights)
        self.betas_pose_loss = BetasPoseLoss(weights)
        self.verts_joints_loss = VertsJointsLoss(weights, smplx)
        self.iprd = InterDistanceLoss(weights, smplx)

    def forward(
        self,
        preds: dict,
        targets: dict,
        Rt: torch.Tensor,
        K: torch.Tensor,
        ptr: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        # Translation Loss
        transl_loss, transl_dict = self.transl_loss(preds["transl"], targets["transl"])

        # Global Orientation Loss
        orient_loss, orient_dict = self.global_orient_loss(
            preds["global_orient"], targets["global_orient"], Rt
        )

        # Betas and Pose Loss
        betas_pose_loss, betas_pose_dict = self.betas_pose_loss(
            preds["betas"],
            targets["betas"],
            preds["body_pose"],
            targets["body_pose"],
        )

        # Vertices and Joints Loss
        verts_joints_loss, verts_joints_dict = self.verts_joints_loss(
            preds, targets, Rt, K
        )

        # Inter-Person Root Distance Loss
        iprd_loss, iprd_dict = self.iprd(preds, targets, ptr)

        loss = (
            transl_loss + orient_loss + betas_pose_loss + verts_joints_loss + iprd_loss
        )

        loss_dict = {
            **transl_dict,
            **orient_dict,
            **betas_pose_dict,
            **verts_joints_dict,
            **iprd_dict,
        }

        return loss, loss_dict

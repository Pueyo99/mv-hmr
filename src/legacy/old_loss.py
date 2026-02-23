from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum, rearrange
from pytorch3d.transforms import (
    axis_angle_to_matrix,
    matrix_to_rotation_6d,
)

from src.utils.geo import get_a_pred_cam, rollout_local_transl_vel
from src.utils.postprocess import get_static_joint_mask
from src.utils.project import fk_v2, project_to_bi01


class SimpleLoss(nn.Module):
    def __init__(self, weight: float):
        super().__init__()
        self.weight = weight
        self.loss_fn = nn.MSELoss(reduction="none")

    def forward(
        self,
        preds: tuple[torch.Tensor, torch.Tensor],
        targets: torch.Tensor,
        mask: torch.Tensor,
    ):
        preds = torch.concat([*preds], dim=-1)
        targets = torch.concat([*targets], dim=-1)

        loss = self.loss_fn(preds, targets)
        mask = mask[..., None].expand(-1, -1, -1, preds.size(-1))  # (P, L, C, D)
        return (mask * loss).mean()


class InCamLoss(nn.Module):
    def __init__(self, weights: dict, body_model: nn.Module):
        super().__init__()
        self.weights = weights
        self.body_model = body_model

    def forward(self, inputs: dict, outputs: dict):
        loss = 0
        loss_dict = {}

        model_output = outputs["model_output"]
        mask = inputs["mask"]

        # Align predictions and GT by substrating the root joints
        pred_c_j3d = fk_v2(
            **outputs["pred_smpl_params_incam"], body_model=self.body_model
        )
        pred_cr_j3d = pred_c_j3d - pred_c_j3d[..., :1, :]

        gt_c_j3d = fk_v2(**inputs["smpl_params_c"], body_model=self.body_model)
        gt_cr_j3d = gt_c_j3d - gt_c_j3d[..., :1, :]  # (P, L, J, 3)

        """Root aligned C-MPJPE Loss overt the 3D joints"""
        if self.weights.cr_j3d > 0.0:
            cr_j3d_loss = F.mse_loss(pred_cr_j3d, gt_cr_j3d, reduction="none")
            cr_j3d_loss = (cr_j3d_loss * mask[..., None, None]).mean()

            loss += cr_j3d_loss * self.weights.cr_j3d
            loss_dict["cr_j3d"] = cr_j3d_loss

        """Camera Translation, using the weak perspective parameters"""
        if self.weights.transl_c > 0.0:
            pred_cam = model_output["pred_cam"]  # (P, L, 3)

            gt_transl = inputs["smpl_params_c"]["transl"]  # (P, L, 3)
            gt_pred_cam = get_a_pred_cam(
                gt_transl, inputs["bbx_xys"], inputs["intrinsics"]
            )  # (P, L, 3)

            gt_pred_cam[gt_pred_cam.isinf()] = -1  # this will be handled by valid_mask

            # Skip gts that are not good during random construction
            gt_j3d_z_min = inputs["gt_j3d"][..., 2].min(dim=-1)[0]
            valid_mask = (
                (gt_j3d_z_min > 0.3)
                * (gt_pred_cam[..., 0] > 0.3)
                * (gt_pred_cam[..., 0] < 5.0)
                * (gt_pred_cam[..., 1] > -3.0)
                * (gt_pred_cam[..., 1] < 3.0)
                * (gt_pred_cam[..., 2] > -3.0)
                * (gt_pred_cam[..., 2] < 3.0)
                * (inputs["bbx_xys"][..., 2] > 0)
            )[..., None]
            transl_c_loss = F.mse_loss(pred_cam, gt_pred_cam, reduction="none")
            transl_c_loss = (transl_c_loss * mask[..., None] * valid_mask).mean()

            loss += transl_c_loss * self.weights.transl_c
            loss_dict["transl_c"] = transl_c_loss

        """2D Joint Loss"""
        if self.weights.j2d > 0.0:
            reproj_z_thr = 0.3
            pred_c_j3d_z0_mask = pred_c_j3d[..., 2].abs() <= reproj_z_thr
            pred_c_j3d[pred_c_j3d_z0_mask] = reproj_z_thr
            gt_c_j3d_z0_mask = gt_c_j3d[..., 2].abs() <= reproj_z_thr
            gt_c_j3d[gt_c_j3d_z0_mask] = reproj_z_thr

            pred_j2d_01 = project_to_bi01(
                pred_c_j3d, inputs["bbx_xys"], inputs["intrinsics"]
            )
            gt_j2d_01 = project_to_bi01(
                gt_c_j3d, inputs["bbx_xys"], inputs["intrinsics"]
            )  # (B, L, J, 2)

            valid_mask = (
                (gt_c_j3d[..., 2] > reproj_z_thr)
                * (pred_c_j3d[..., 2] > reproj_z_thr)  # Be safe
                * (gt_j2d_01[..., 0] > 0.0)
                * (gt_j2d_01[..., 0] < 1.0)
                * (gt_j2d_01[..., 1] > 0.0)
                * (gt_j2d_01[..., 1] < 1.0)
            )[..., None]
            # Do not supervise on 3dpw
            j2d_loss = F.mse_loss(pred_j2d_01, gt_j2d_01, reduction="none")

            j2d_loss = (j2d_loss * mask[..., None, None] * valid_mask).mean()

            loss += j2d_loss * self.weights.j2d
            loss_dict["j2d"] = j2d_loss

        """Root Aligned 3D Vertices Loss """
        if self.weights.cr_verts > 0.0:
            pred_c_verts437, pred_c_j17 = self.body_model(
                **outputs["pred_smpl_params_incam"]
            )
            root_ = pred_c_j17[..., [11, 12], :].mean(-2, keepdim=True)
            pred_cr_verts437 = pred_c_verts437 - root_

            gt_cr_verts437 = inputs["gt_cr_verts437"]  # (B, L, 437, 3)
            cr_vert_loss = F.mse_loss(
                pred_cr_verts437, gt_cr_verts437, reduction="none"
            )
            cr_vert_loss = (cr_vert_loss * mask[..., None, None]).mean()

            loss += cr_vert_loss * self.weights.cr_verts
            loss_dict["cr_vert"] = cr_vert_loss

        """2D Vertices Loss"""
        if self.weights.verts2d > 0:
            gt_c_verts437 = inputs["gt_c_verts437"]  # (B, L, 437, 3)

            # prevent divide 0 or small value to overflow(fp16)
            reproj_z_thr = 0.3
            pred_c_verts437_z0_mask = pred_c_verts437[..., 2].abs() <= reproj_z_thr
            pred_c_verts437[pred_c_verts437_z0_mask] = reproj_z_thr

            gt_c_verts437_z0_mask = gt_c_verts437[..., 2].abs() <= reproj_z_thr
            gt_c_verts437[gt_c_verts437_z0_mask] = reproj_z_thr

            if inputs["bbx_xys"].sum(dim=-1).min() == 0:
                print("bbx_xys should not be zero")
                print(inputs["meta"]["sample_id"])

            pred_verts2d_01 = project_to_bi01(
                pred_c_verts437, inputs["bbx_xys"], inputs["intrinsics"]
            )
            gt_verts2d_01 = project_to_bi01(
                gt_c_verts437, inputs["bbx_xys"], inputs["intrinsics"]
            )  # (B, L, 437, 2)

            valid_mask = (
                (gt_c_verts437[..., 2] > reproj_z_thr)
                * (pred_c_verts437[..., 2] > reproj_z_thr)  # Be safe
                * (gt_verts2d_01[..., 0] > 0.0)
                * (gt_verts2d_01[..., 0] < 1.0)
                * (gt_verts2d_01[..., 1] > 0.0)
                * (gt_verts2d_01[..., 1] < 1.0)
            )[..., None]

            verts2d_loss = F.mse_loss(pred_verts2d_01, gt_verts2d_01, reduction="none")

            # FIXME: find the reason why this happens, probably due to project_to_bi01
            verts2d_loss = (verts2d_loss * mask[..., None, None] * valid_mask).mean()

            loss += verts2d_loss * self.weights.verts2d
            loss_dict["verts2d"] = verts2d_loss

        return loss, loss_dict


class GlobalLoss(nn.Module):
    def __init__(self, weights: dict, body_model: nn.Module):
        super().__init__()
        self.weights = weights
        self.body_model = body_model

    def forward(self, inputs: dict, outputs: dict):
        loss = 0
        loss_dict = {}

        decode_dict = outputs["decode_dict"]

        mask = inputs["mask"].clone()  # (P, L, C)

        """Global Translation Loss via Rollout"""
        if self.weights.transl_w > 0.0:
            gt_transl_w = inputs["smpl_params_w"]["transl"]
            gt_global_orient_w = inputs["smpl_params_w"]["global_orient"]
            local_transl_vel = decode_dict["local_transl_vel"]

            pred_transl_w = rollout_local_transl_vel(
                local_transl_vel, gt_global_orient_w, gt_transl_w[:, [0]]
            )

            trans_w_loss = F.l1_loss(pred_transl_w, gt_transl_w, reduction="none")
            trans_w_loss = (trans_w_loss * mask[..., None]).mean()

            loss += trans_w_loss * self.weights.transl_w
            loss_dict["transl_w"] = trans_w_loss

        if self.weights.static_conf_bce > 0.0:
            vel_thr = 0.15
            assert vel_thr > 0.0

            # fmt: off
            # Joints: [L_Ankle, L_foot, R_Ankle, R_foot, L_wrist, R_wrist]
            joint_ids = [7, 10, 8, 11, 20, 21]
            # fmt: on

            gt_w_j3d = fk_v2(**inputs["smpl_params_w"], body_model=self.body_model)

            static_gt = get_static_joint_mask(
                gt_w_j3d, vel_thr=vel_thr, repeat_last=True
            )  # (B, L, J)
            static_gt = static_gt[..., joint_ids, :].float()  # (B, L, J')
            pred_static_conf_logits = outputs["model_output"]["static_conf_logits"]

            static_conf_loss = F.binary_cross_entropy_with_logits(
                pred_static_conf_logits, static_gt, reduction="none"
            )
            static_conf_loss = (static_conf_loss * mask[..., None]).mean()
            loss += static_conf_loss * self.weights.static_conf_bce
            loss_dict["static_conf"] = static_conf_loss

        return loss, loss_dict


class InterDistanceLoss(nn.Module):
    def __init__(self, weight: float, smplx: nn.Module):
        super().__init__()
        self.weight = weight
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

        return (loss / n_seq) * self.weight


class WorldLoss(nn.Module):
    def __init__(
        self,
        weights: dict,
        smplx: nn.Module,
        rot_rep: Literal["rotmat", "6d"] = "rotmat",
        loss_fn: Literal["mse", "l1"] = "mse",
    ):
        super().__init__()
        self.weights = weights
        self.smplx = smplx

        self.rot_rep: Literal["rotmat", "6d"] = "rotmat"

        if loss_fn == "mse":
            self.loss_fn = F.mse_loss
        elif loss_fn == "l1":
            self.loss_fn = F.l1_loss

    # TODO: verify the correctness
    def forward(self, preds_c: dict, targets_w: dict, extrinsics: torch.Tensor):
        # (P, L, C, V/J, 3)
        pred_verts_c, pred_joints_c = self.smplx(**preds_c)
        # (P, L, V/J, 3)
        gt_verts_w, gt_joints_w = self.smplx(**targets_w)

        # Get transformation from camera to world
        R_c2w = extrinsics[..., :3, :3].mT  # (P, L, C, 3, 3)
        t_c2w = -einsum(R_c2w, extrinsics[..., :3, 3], "... i j, ... j -> ... i")
        t = t_c2w.unsqueeze(-2)  # (P, L, C, 1, 3)

        pred_verts_w = einsum(R_c2w, pred_verts_c, "... i j, ... v j -> ... v i") + t
        pred_joints_w = einsum(R_c2w, pred_joints_c, "... i j, ... v j -> ... v i") + t

        # Expand GT to match Camera dimensions
        gt_verts_w = gt_verts_w.unsqueeze(2).expand_as(pred_verts_w)
        gt_joints_w = gt_joints_w.unsqueeze(2).expand_as(pred_joints_w)

        verts_loss = (
            F.mse_loss(pred_verts_w, gt_verts_w, reduction="mean")
            * self.weights["verts_w"]
        )
        joints_loss = (
            F.mse_loss(pred_joints_w, gt_joints_w, reduction="mean")
            * self.weights["joints_w"]
        )

        # Convert predicted global orientation to world
        pred_orient_c = axis_angle_to_matrix(preds_c["global_orient"])
        pred_orient_w = einsum(R_c2w, pred_orient_c, "... i j, ... j k -> ... i k")

        # Compute the loss using the appropiate rotation representation

        if self.rot_rep == "rotmat":
            gt_orient_w = axis_angle_to_matrix(
                targets_w["global_orient"]
            )  # (P, L, 3, 3)
            gt_orient_w = gt_orient_w.unsqueeze(2).expand_as(pred_orient_w)

        elif self.rot_rep == "6d":
            pred_orient_w = matrix_to_rotation_6d(pred_orient_w)
            gt_orient_w = matrix_to_rotation_6d(
                axis_angle_to_matrix(targets_w["global_orient"])
            )
            gt_orient_w = gt_orient_w.unsqueeze(2).expand_as(pred_orient_w)

        orient_loss = (
            self.loss_fn(pred_orient_w, gt_orient_w, reduction="mean")
            * self.weights["global_orient_w"]
        )

        loss = verts_loss + joints_loss + orient_loss
        loss_dict = {
            "verts_w": verts_loss,
            "joints_w": joints_loss,
            "global_orient_w": orient_loss,
        }

        return loss, loss_dict

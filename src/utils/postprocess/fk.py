"""Shared FK helpers for postprocessing. All operate on world-space (P, L, ...) params."""

import torch
from pytorch3d.transforms import axis_angle_to_matrix

import src.utils.matrix as matrix
from src.utils.net import gaussian_smooth
from src.utils.smplx_layer import SMPLXLayer

# SMPL-X kinematic joint indices for the 12 body COCO keypoints (shoulders → ankles).
# Skips face landmarks (nose/eyes/ears, COCO 0-4) which require J_regressor_extra.
SMPLX_TO_COCO_BODY = torch.tensor([16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8])
COCO_BODY_IDX      = torch.tensor([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])

# Dict-based cache keyed by vert_ids_path (None = full 10475-vert model)
SMPLX_LAYERS: dict = {}


def _get_layer(vert_ids_path=None) -> SMPLXLayer:
    if vert_ids_path not in SMPLX_LAYERS:
        SMPLX_LAYERS[vert_ids_path] = SMPLXLayer(
            full_vertices=vert_ids_path is None,
            vert_ids_path=vert_ids_path,
        )
    return SMPLX_LAYERS[vert_ids_path]



def get_static_joint_mask(w_j3d, vel_thr=0.25, smooth=False, repeat_last=False):
    """Compute per-joint static mask from world-space joint velocities.

    w_j3d: (*, L, J, 3)
    vel_thr: velocity threshold in m/s (HuMoR uses 0.15)
    Returns: bool tensor (*, L-1, J), or (*, L, J) if repeat_last=True
    """
    joint_v = (w_j3d[..., 1:, :, :] - w_j3d[..., :-1, :, :]).pow(2).sum(-1).sqrt() / 0.033
    if smooth:
        joint_v = gaussian_smooth(joint_v, 3, -2)
    mask = joint_v < vel_thr
    if repeat_last:
        mask = torch.cat([mask, mask[..., [-1], :]], dim=-2)
    return mask


def fk_world(params: dict) -> torch.Tensor:
    """Run FK on world-space SMPL params and return 55 joints (P, L, 55, 3).

    params keys: body_pose (P,L,63), betas (P,10) or (P,L,10),
                 global_orient (P,L,3), transl (P,L,3).
    """
    smplx = _get_layer().to(params["body_pose"].device)
    P, L = params["body_pose"].shape[:2]
    betas = params["betas"]
    if betas.ndim == 2:
        betas = betas.unsqueeze(1).expand(P, L, -1)
    _, joints = smplx(
        body_pose=params["body_pose"].reshape(P * L, -1),
        betas=betas.reshape(P * L, -1),
        global_orient=params["global_orient"].reshape(P * L, -1),
        transl=params["transl"].reshape(P * L, -1),
    )
    return joints.reshape(P, L, -1, 3)  # (P, L, 55, 3)



def get_smplx_hand_means(device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (left_hand_mean, right_hand_mean) each (45,) from the SMPLXLayer."""
    model = _get_layer().to(device)
    return model.left_hand_mean.detach(), model.right_hand_mean.detach()


def fk_world_verts(
    params: dict,
    lhand_pose: torch.Tensor | None = None,
    rhand_pose: torch.Tensor | None = None,
    vert_ids_path: str | None = None,
) -> torch.Tensor:
    """Run FK and return SMPL-X vertices (P, L, V, 3).

    Args:
        params: body_pose (P,L,63), betas (P,10), global_orient (P,L,3), transl (P,L,3).
        lhand_pose: (P, L, 45) left hand pose in axis-angle; None = model mean.
        rhand_pose: (P, L, 45) right hand pose in axis-angle; None = model mean.
        vert_ids_path: path to .npy file of vertex indices to generate; None = full 10475.
    """
    model = _get_layer(vert_ids_path).to(params["body_pose"].device)
    P, L = params["body_pose"].shape[:2]
    betas = params["betas"]
    if betas.ndim == 2:
        betas = betas.unsqueeze(1).expand(P, L, -1)
    verts, _ = model(
        body_pose=params["body_pose"].reshape(P * L, -1),
        betas=betas.reshape(P * L, -1),
        global_orient=params["global_orient"].reshape(P * L, -1),
        transl=params["transl"].reshape(P * L, -1),
        left_hand_pose=lhand_pose.reshape(P * L, -1) if lhand_pose is not None else None,
        right_hand_pose=rhand_pose.reshape(P * L, -1) if rhand_pose is not None else None,
    )
    return verts.reshape(P, L, -1, 3)  # (P, L, V, 3) — V=10475, 2621, or 437


def fk_world_intermediate(params: dict):
    """Run FK and return (joints, local_mat, fk_mat) for IK use.

    Uses first 22 body joints. Returns joints (P, L, 22, 3) and
    4x4 transform matrices (P, L, 22, 4, 4).
    """
    body_model = _get_layer().to(params["body_pose"].device)
    P, L = params["body_pose"].shape[:2]
    betas = params["betas"]
    if betas.ndim == 2:
        betas = betas.unsqueeze(1).expand(P, L, -1)

    aa = torch.cat([params["global_orient"], params["body_pose"]], dim=-1)  # (P, L, 66)
    rotmat = axis_angle_to_matrix(aa.reshape(P, L, 22, 3))                  # (P, L, 22, 3, 3)

    skeleton = body_model.get_skeleton(betas)[..., :22, :]
    parents_tensor = body_model.parents[:22]
    local_skeleton = skeleton - skeleton[..., parents_tensor, :]
    local_skeleton = torch.cat([skeleton[..., :1, :], local_skeleton[..., 1:, :]], dim=-2)

    if "transl" in params and params["transl"] is not None:
        local_skeleton[..., 0, :] = local_skeleton[..., 0, :] + params["transl"]

    local_mat = matrix.get_TRS(rotmat, local_skeleton)
    fk_mat = matrix.forward_kinematics(local_mat, parents_tensor.tolist())
    joints = matrix.get_position(fk_mat)                                    # (P, L, 22, 3)
    return joints, local_mat, fk_mat

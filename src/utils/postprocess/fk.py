"""Shared FK helpers for postprocessing. All operate on world-space (P, L, ...) params."""

import torch
from pytorch3d.transforms import axis_angle_to_matrix

import src.utils.matrix as matrix
from src.utils.net import gaussian_smooth
from src.utils.smplx_layer import SMPLXLayer
from src.utils.smplx_lite import SmplxLiteV437Coco17

# Lazy-initialized singletons
_smplx: SMPLXLayer = None
_smplx_lite: SmplxLiteV437Coco17 = None
_smplx_coco17: SmplxLiteV437Coco17 = None
_smplx_full_layer: SMPLXLayer = None   # full_vertices=True  (10475 verts)
_smplx_sparse_layer: SMPLXLayer = None  # full_vertices=False (437 verts)


def _get_smplx() -> SMPLXLayer:
    global _smplx
    if _smplx is None:
        _smplx = SMPLXLayer()
    return _smplx


def _get_smplx_lite() -> SmplxLiteV437Coco17:
    global _smplx_lite
    if _smplx_lite is None:
        _smplx_lite = SmplxLiteV437Coco17()
    return _smplx_lite


def _get_smplx_coco17() -> SmplxLiteV437Coco17:
    global _smplx_coco17
    if _smplx_coco17 is None:
        _smplx_coco17 = SmplxLiteV437Coco17()
    return _smplx_coco17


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
    smplx = _get_smplx().to(params["body_pose"].device)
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


def fk_world_coco17(params: dict) -> torch.Tensor:
    """Run FK on world-space SMPL params and return COCO17 joints (P, L, 17, 3)."""
    model = _get_smplx_coco17().to(params["body_pose"].device)
    P, L = params["body_pose"].shape[:2]
    betas = params["betas"]
    if betas.ndim == 2:
        betas = betas.unsqueeze(1).expand(P, L, -1)
    _, joints = model(
        body_pose=params["body_pose"].reshape(P * L, -1),
        betas=betas.reshape(P * L, -1),
        global_orient=params["global_orient"].reshape(P * L, -1),
        transl=params["transl"].reshape(P * L, -1),
    )
    return joints.reshape(P, L, 17, 3)  # (P, L, 17, 3)


def _get_smplx_full_layer(full_vertices: bool = True) -> SMPLXLayer:
    global _smplx_full_layer, _smplx_sparse_layer
    if full_vertices:
        if _smplx_full_layer is None:
            _smplx_full_layer = SMPLXLayer(full_vertices=True)
        return _smplx_full_layer
    else:
        if _smplx_sparse_layer is None:
            _smplx_sparse_layer = SMPLXLayer(full_vertices=False)
        return _smplx_sparse_layer


def get_smplx_hand_means(device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (left_hand_mean, right_hand_mean) each (45,) from the SMPLXLayer."""
    model = _get_smplx_full_layer().to(device)
    return model.left_hand_mean.detach(), model.right_hand_mean.detach()


def fk_world_verts(
    params: dict,
    lhand_pose: torch.Tensor | None = None,
    rhand_pose: torch.Tensor | None = None,
    full_vertices: bool = True,
) -> torch.Tensor:
    """Run FK and return SMPL-X vertices (P, L, V, 3).

    Args:
        params: body_pose (P,L,63), betas (P,10), global_orient (P,L,3), transl (P,L,3).
        lhand_pose: (P, L, 45) left hand pose in axis-angle; None = model mean.
        rhand_pose: (P, L, 45) right hand pose in axis-angle; None = model mean.
        full_vertices: True → 10475 vertices (accurate SDF); False → 437 vertices (faster).
    """
    model = _get_smplx_full_layer(full_vertices).to(params["body_pose"].device)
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
    return verts.reshape(P, L, -1, 3)  # (P, L, V, 3) — V=10475 or 437


def fk_world_intermediate(params: dict):
    """Run FK and return (joints, local_mat, fk_mat) for IK use.

    Uses first 22 body joints. Returns joints (P, L, 22, 3) and
    4x4 transform matrices (P, L, 22, 4, 4).
    """
    body_model = _get_smplx_lite().to(params["body_pose"].device)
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

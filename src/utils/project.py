import torch
from pytorch3d.transforms import axis_angle_to_matrix

import src.utils.matrix as matrix
from src.utils.smplx_lite import SmplxLiteV437Coco17


def convert_bbx_xys_to_lurb(bbx_xys):
    """
    Args: bbx_xys (..., 3) -> bbx_lurb (..., 4)
    """
    size = bbx_xys[..., 2:]
    center = bbx_xys[..., :2]
    lurb = torch.cat([center - size / 2, center + size / 2], dim=-1)
    return lurb


def cvt_to_bi01_p2d(p2d, bbx_lurb):
    """
    p2d: (..., (N), 2)
    bbx_lurb: (..., 4)
    """
    if len(p2d.shape) == len(bbx_lurb.shape) + 1:
        bbx_lurb = bbx_lurb[..., None, :]

    bbx_wh = bbx_lurb[..., 2:] - bbx_lurb[..., :2]
    bi01_p2d = (p2d - bbx_lurb[..., :2]) / bbx_wh
    return bi01_p2d


def project_to_bi01(points, bbx_xys, K_fullimg):
    """
    points: (B, L, J, 3)
    bbx_xys: (B, L, 3)
    K_fullimg: (B, L, 3, 3)
    """
    # p2d = project_p2d(points, K_fullimg)
    p2d = perspective_projection(points, K_fullimg)
    bbx_lurb = convert_bbx_xys_to_lurb(bbx_xys)
    p2d_bi01 = cvt_to_bi01_p2d(p2d, bbx_lurb)
    return p2d_bi01


def perspective_projection(points: torch.Tensor, K: torch.Tensor):
    # points: (..., J, 3)
    # K: (..., 3, 3)
    projected_points = points / points[..., -1].unsqueeze(-1)
    projected_points = torch.einsum("...ij,...kj->...ki", K, projected_points.float())
    return projected_points[..., :-1]


def safely_render_x3d_K(x3d, K_fullimg, thr):
    """
    Args:
        x3d: (..., V, 3), should as least have a safe points (not examined here)
        K_fullimg: (..., 3, 3)
    Returns:
        bbx_xys: (..., 3)
        i_x2d: (..., V, 2)
    """
    #  For each frame, update unsafe z (<thr) to safe z (max)
    x3d = x3d.clone()  # (B, L, V, 3)
    x3d_unsafe_mask = x3d[..., 2] < thr  # (B, L, V)
    if (x3d_unsafe_mask).sum() > 0:
        x3d[..., 2][x3d_unsafe_mask] = thr

    # Render
    i_x2d = perspective_projection(x3d, K_fullimg)  # (B, L, P, V, 2)
    return i_x2d


def fk_v2(
    body_pose,
    betas,
    global_orient=None,
    transl=None,
    get_intermediate=False,
    body_model=SmplxLiteV437Coco17(),
):
    """
    Args:
        body_pose: (P, L, 63)
        betas: (P, L, 10)
        global_orient: (P, L, 3)
    Returns:
        joints: (P, L, 22, 3)
    """
    P, L, C = body_pose.shape[:3]
    if global_orient is None:
        global_orient = torch.zeros((P, L, C, 3), device=body_pose.device)
    aa = torch.cat([global_orient, body_pose], dim=-1).reshape(P, L, C, -1, 3)
    rotmat = axis_angle_to_matrix(aa)  # (P, L, 22, 3, 3)

    skeleton = body_model.get_skeleton(betas)[..., :22, :]  # (P, L, C, 22, 3)
    parents_tensor = body_model.parents[:22]
    local_skeleton = skeleton - skeleton[..., parents_tensor, :]
    local_skeleton = torch.cat(
        [skeleton[..., :1, :], local_skeleton[..., 1:, :]], dim=-2
    )

    if transl is not None:
        local_skeleton[..., 0, :] += transl  # P, L, C, 22, 3

    mat = matrix.get_TRS(rotmat, local_skeleton)  # P, L, 22, 4, 4
    fk_mat = matrix.forward_kinematics(mat, parents_tensor.tolist())  # P, L, 22, 4, 4
    joints = matrix.get_position(fk_mat)  # P, L, 22, 3
    if not get_intermediate:
        return joints
    else:
        return joints, mat, fk_mat

import torch


def compute_cliff_bbx(bbx_xys, K_fullimg):
    """Compute the CLIFF bounding box representation from bounding boxes in pixel space.
    Args:
        bbx_xys: (..., 3), in pixel space described by K_fullimg
        K_fullimg: (..., 3, 3)
    Returns:
        bbox_info: (..., 3)
    """
    fl = K_fullimg[..., 0, 0].unsqueeze(-1)
    icx = K_fullimg[..., 0, 2]
    icy = K_fullimg[..., 1, 2]

    cx, cy, b = bbx_xys[..., 0], bbx_xys[..., 1], bbx_xys[..., 2]
    bbox_info = torch.stack([cx - icx, cy - icy, b], dim=-1)
    bbox_info = bbox_info / fl

    return bbox_info


def compute_transl_full_cam(pred_cam, bbx_xys, K_fullimg):
    s, tx, ty = pred_cam[..., 0], pred_cam[..., 1], pred_cam[..., 2]
    focal_length = K_fullimg[..., 0, 0]

    icx = K_fullimg[..., 0, 2]
    icy = K_fullimg[..., 1, 2]
    sb = s * bbx_xys[..., 2]
    cx = 2 * (bbx_xys[..., 0] - icx) / (sb + 1e-9)
    cy = 2 * (bbx_xys[..., 1] - icy) / (sb + 1e-9)
    tz = 2 * focal_length / (sb + 1e-9)

    cam_t = torch.stack([tx + cx, ty + cy, tz], dim=-1)
    return cam_t


def transl_to_weak_cam(transl, bbx_xys, K_fullimg):
    """Inverse of compute_transl_full_cam: convert 3D camera-space translation to weak-perspective camera parameters.

    Args:
        transl: (..., 3) translation in camera space (tx, ty, tz)
        bbx_xys: (..., 3) bounding box (cx, cy, size) in pixel space
        K_fullimg: (..., 3, 3) camera intrinsic matrix

    Returns:
        weak_cam: (..., 3) weak perspective parameters (s, tx, ty)
    """
    f = K_fullimg[..., 0, 0]
    cx = K_fullimg[..., 0, 2]
    cy = K_fullimg[..., 1, 2]

    # Inverse formula: s = 2*f / (tz * bbox_size)
    s = 2 * f / (transl[..., 2] * bbx_xys[..., 2] + 1e-8)

    # tx_pred = tx - tz/f * (bbx_cx - image_cx)
    tx = transl[..., 0] - transl[..., 2] / f * (bbx_xys[..., 0] - cx)

    # ty_pred = ty - tz/f * (bbx_cy - image_cy)
    ty = transl[..., 1] - transl[..., 2] / f * (bbx_xys[..., 1] - cy)

    weak_cam = torch.stack([s, tx, ty], dim=-1)
    return weak_cam

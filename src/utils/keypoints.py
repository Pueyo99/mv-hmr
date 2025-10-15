import torch


def multicam_3d_to_2d(points_c: torch.Tensor, K: torch.Tensor):
    """
    Project 3D points to 2D using only the intrinsic matrix (no distortion).
    Args:
        points_wc(torch.Tensor): 3D points of shape (..., C, N, 3).
        K (torch.Tensor): Camera intrinsic matrix of shape (..., C, 3, 3).
    Returns:
        torch.Tensor: Projected 2D points of shape (N, 2).
    """

    # Normalize by depth to get undistorted normalized coordinates
    x_norm = points_c[..., 0] / points_c[..., 2]  # (..., N)
    y_norm = points_c[..., 1] / points_c[..., 2]  # (..., N)

    normalized_points = torch.stack(
        [x_norm, y_norm, torch.ones_like(x_norm)], dim=-1
    )  # (..., N, 3)

    # Apply intrinsic matrix to get pixel coordinates
    pixels_h = torch.einsum(
        "...cji,...cni->...cnj", K, normalized_points
    )  # (..., N, 3)

    # Convert from homogeneous to 2D pixel coordinates
    pixels = pixels_h[..., :2] / pixels_h[..., 2:]  # (..., N, 2)

    return pixels


def kps_to_bbx(keypoints, img_dimensions, enlargement_factor=1.2):
    """
    Calculate bounding boxes in xys format for a sequence of keypoints with an optional enlargement factor.

    Parameters:
    keypoints_sequence (numpy.ndarray): Array of keypoints with shape (P, L, C, N, 3)
        P: number of persons
        L: sequence length (e.g., number of frames)
        C: number of cameras
        N: number of keypoints per frame
        3: [x, y, confidence]
    img_dimensions (tuple): Tuple containing image dimensions (height, width).
    enlargement_factor (float): Factor to enlarge the bounding box.
        1.0 means original size, 1.2 means 20% larger, etc.

    Returns:
    numpy.ndarray: Bounding boxes with shape (L, 3)
        Each row represents [x_center, y_center, scale] for a frame
    """

    height, width = img_dimensions
    P, L, C, J, D = keypoints.shape

    # Initialize output array
    bounding_boxes = torch.zeros((P, L, C, 4), dtype=torch.float32)
    valid_keypoints = torch.zeros((P, L, C, J, 2), dtype=torch.float32)
    valid_keypoints[..., 0] = torch.clamp(keypoints[..., 0], 0, width)
    valid_keypoints[..., 1] = torch.clamp(keypoints[..., 1], 0, height)

    # Calculate bounding box
    x_coords = valid_keypoints[..., 0]
    y_coords = valid_keypoints[..., 1]

    x_min = torch.min(x_coords, dim=-1).values
    y_min = torch.min(y_coords, dim=-1).values
    x_max = torch.max(x_coords, dim=-1).values
    y_max = torch.max(y_coords, dim=-1).values

    # Calculate center of the bounding box
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2

    # Calculate width and height
    bb_width = x_max - x_min
    bb_height = y_max - y_min

    # Apply enlargement factor
    new_width = bb_width * enlargement_factor
    new_height = bb_height * enlargement_factor

    # Calculate new bounding box coordinates from the center
    new_x_min = center_x - (new_width / 2)
    new_y_min = center_y - (new_height / 2)
    new_x_max = center_x + (new_width / 2)
    new_y_max = center_y + (new_height / 2)

    # Ensure bounding box is within image dimensions
    new_x_min = torch.maximum(torch.tensor([0]), new_x_min)
    new_y_min = torch.maximum(torch.tensor([0]), new_y_min)
    new_x_max = torch.minimum(torch.tensor([width]), new_x_max)
    new_y_max = torch.minimum(torch.tensor([height]), new_y_max)

    bounding_boxes = torch.stack([new_x_min, new_y_min, new_x_max, new_y_max], dim=-1)

    return convert_bbox_corners_to_xy_scale(bounding_boxes), bounding_boxes


def convert_bbox_corners_to_xy_scale(boxes):
    """
    Convert bounding boxes from corner format (x1, y1, x2, y2) to center format (x_center, y_center, scale).
    Args:
        boxes (torch.Tensor): Bounding boxes in corner format with shape (..., 4).
    Returns:
        torch.Tensor: Bounding boxes in center format with shape (..., 3).
    """

    x1 = boxes[..., 0]
    y1 = boxes[..., 1]
    x2 = boxes[..., 2]
    y2 = boxes[..., 3]

    # Calculate center coordinates
    x_center = (x1 + x2) / 2
    y_center = (y1 + y2) / 2

    width = x2 - x1
    height = y2 - y1
    scale = torch.maximum(width, height)
    # scale = scale / 200.0  # Normalize to the scale used in the model

    return torch.stack([x_center, y_center, scale], dim=-1)


def normalize_kp2d(obs_kp2d, bbx_xys, clamp_scale_min=False):
    """
    Args:
        obs_kp2d: (..., J, 3) [x, y, c]
        bbx_xys: (..., 3)
    Returns:
        obs: (..., 3)  [x, y, c]
    """
    obs_xy = obs_kp2d[..., :2]  # (B, L, J, 2)
    obs_conf = obs_kp2d[..., 2]  # (B, L, J)
    center = bbx_xys[..., :2]
    scale = bbx_xys[..., [2]]

    # Mark keypoints outside the bounding box as invisible
    xy_max = center + scale / 2
    xy_min = center - scale / 2
    invisible_mask = (
        (obs_xy[..., 0] < xy_min[..., None, 0])
        + (obs_xy[..., 0] > xy_max[..., None, 0])
        + (obs_xy[..., 1] < xy_min[..., None, 1])
        + (obs_xy[..., 1] > xy_max[..., None, 1])
    )
    obs_conf = obs_conf * ~invisible_mask
    if clamp_scale_min:
        scale = scale.clamp(min=1e-5)
    normalized_obs_xy = 2 * (obs_xy - center.unsqueeze(-2)) / scale.unsqueeze(-2)

    return torch.cat([normalized_obs_xy, obs_conf[..., None]], dim=-1)

"""PromptHMR-style gradient-based postprocessing for world-space trajectory refinement.

Single optimization loop over all SMPL-X kinematic parameters:

  Params:  transl_delta, orient_delta, body_pose_delta, lhand_delta, rhand_delta
  Losses:
    - 2D reprojection (GMOF, normalized by bbox size, averaged over cameras)
    - Contact velocity loss (6 foot/wrist joints, weighted by static_conf_logits)
    - Trajectory smoothness: velocity + acceleration on full translation
    - SDF interpenetration loss (only when P ≥ 2 and loss_interpen_w > 0)

Coordinate convention: z is vertical (up).

inputs = {
    "smpl_params": {
        "body_pose":     (P, L, 63),
        "betas":         (P, 10),
        "global_orient": (P, L, 3),
        "transl":        (P, L, 3),
    },
    "static_conf_logits": (P, L, 6),
    "joints_2d":  (P, L, C, 17, 2),   -- observed 2D keypoints (pixels)
    "intrinsics": (P, L, C, 3, 3),
    "extrinsics": (P, L, C, 3, 4),    -- [R | t], world-to-camera
    "bbx_xys":    (P, L, C, 3),       -- (cx, cy, size)
}
"""

import torch
from torch.amp import autocast
from tqdm import tqdm

from src.utils.postprocess.fk import fk_world, fk_world_coco17, fk_world_verts, get_smplx_hand_means
from src.utils.postprocess.interpen import interpenetration_loss


def _gmof(x, sigma=100.0):
    """Geman-McClure robust loss."""
    x2 = x ** 2
    s2 = sigma ** 2
    return (s2 * x2) / (s2 + x2)


def _project(joints_w, extrinsics, intrinsics):
    """Project world-space joints through each camera.

    Args:
        joints_w:   (P, L, J, 3) world-space joints
        extrinsics: (P, L, C, 3, 4) [R | t] world-to-camera
        intrinsics: (P, L, C, 3, 3)

    Returns:
        (P, L, C, J, 2) pixel coordinates
    """
    R = extrinsics[..., :3, :3]   # (P, L, C, 3, 3)
    t = extrinsics[..., :3, 3]    # (P, L, C, 3)

    # (P, L, 1, J, 3, 1) × (P, L, C, 1, 3, 3) → (P, L, C, J, 3)
    j = joints_w.unsqueeze(2).unsqueeze(-1)               # (P, L, 1, J, 3, 1)
    j_cam = (R.unsqueeze(3) @ j).squeeze(-1)              # (P, L, C, J, 3)
    j_cam = j_cam + t.unsqueeze(3)                        # (P, L, C, J, 3)

    # perspective divide
    pj = (intrinsics.unsqueeze(3) @ j_cam.unsqueeze(-1)).squeeze(-1)  # (P, L, C, J, 3)
    pj = pj[..., :2] / pj[..., 2:3].clamp(min=1e-6)
    return pj  # (P, L, C, J, 2)


@autocast("cuda", enabled=False)
def postprocess(
    inputs,
    n_iters=100,
    lr=0.3,
    loss_kp_w=0.5,
    loss_interpen_w=2e3,
    sdf_iters=0,
    full_vertices=True,
    scene_ptr=None,
):
    """Single-loop PromptHMR postprocessing.

    Args:
        inputs: dict with keys described in module docstring.
        n_iters: LBFGS outer steps.
        lr: learning rate.
        loss_kp_w: weight for 2D reprojection loss.
        loss_interpen_w: weight for SDF interpenetration loss. 0 or P < 2 disables it entirely.
        sdf_iters: number of *final* outer steps that include the SDF loss. 0 disables SDF.
        full_vertices: True → 10475 SMPL-X vertices for SDF (accurate); False → 437 (faster).
        scene_ptr: 1-D int tensor (n_scenes+1) marking scene boundaries in P dim.
                   If None, all P people are one scene.

    Returns:
        dict with keys:
            transl        (P, L, 3)
            global_orient (P, L, 3)  — axis-angle
            body_pose     (P, L, 63) — axis-angle, first 21 body joints
    """
    params = inputs["smpl_params"]
    device = params["transl"].device
    P = params["transl"].shape[0]
    L = params["transl"].shape[1]

    transl_init = params["transl"].detach().float()         # (P, L, 3)
    orient_init = params["global_orient"].detach().float()  # (P, L, 3)
    pose_init   = params["body_pose"].detach().float()      # (P, L, 63)
    conf_logits = inputs["static_conf_logits"].detach().float()  # (P, L, 6)

    joints_2d  = inputs["joints_2d"].detach().float()   # (P, L, C, 17, 2)
    intrinsics = inputs["intrinsics"].detach().float()  # (P, L, C, 3, 3)
    extrinsics = inputs["extrinsics"].detach().float()  # (P, L, C, 3, 4)
    bbx_size   = inputs["bbx_xys"][..., 2].detach().float().clamp(min=1e-6)  # (P, L, C)

    contact_joint_ids = [7, 10, 8, 11, 20, 21]  # ankles, feet, wrists

    lhand_mean, rhand_mean = get_smplx_hand_means(device)
    lhand_anchor = lhand_mean.expand(P, L, -1).contiguous()  # (P, L, 45)
    rhand_anchor = rhand_mean.expand(P, L, -1).contiguous()  # (P, L, 45)

    transl_delta = torch.zeros_like(transl_init, requires_grad=True)
    orient_delta = torch.zeros_like(orient_init, requires_grad=True)
    pose_delta   = torch.zeros_like(pose_init,   requires_grad=True)
    lhand_delta  = torch.zeros(P, L, 45, device=device, dtype=torch.float32, requires_grad=True)
    rhand_delta  = torch.zeros(P, L, 45, device=device, dtype=torch.float32, requires_grad=True)

    opt = torch.optim.LBFGS(
        [transl_delta, orient_delta, pose_delta, lhand_delta, rhand_delta],
        lr=lr,
        max_iter=6,
        history_size=10,
        line_search_fn="strong_wolfe",
    )

    can_interpen = loss_interpen_w > 0 and P >= 2 and sdf_iters > 0
    sdf_start    = n_iters - sdf_iters  # outer step index at which SDF activates

    # Mutable flag toggled by the outer loop before each opt.step(closure).
    _state = {"use_sdf": False}
    _last  = {"kp": 0.0, "contact": 0.0, "smooth": 0.0, "interpen": 0.0}

    def closure():
        opt.zero_grad()

        p_cur = {
            "body_pose":     pose_init   + pose_delta,
            "betas":         params["betas"].detach().float(),
            "global_orient": orient_init + orient_delta,
            "transl":        transl_init + transl_delta,
        }
        transl_cur = transl_init + transl_delta  # (P, L, 3)

        # --- 2D reprojection ---
        joints_coco = fk_world_coco17(p_cur)              # (P, L, 17, 3)
        pj = _project(joints_coco, extrinsics, intrinsics)  # (P, L, C, 17, 2)
        diff = pj - joints_2d                              # (P, L, C, 17, 2)
        loss_kp = (_gmof(diff) / bbx_size[..., None, None]).mean()

        # --- Contact velocity ---
        joints    = fk_world(p_cur)                        # (P, L, 55, 3)
        j_contact = joints[:, :, contact_joint_ids]        # (P, L, 6, 3)
        vel_c     = (j_contact[:, 1:] - j_contact[:, :-1]).pow(2).sum(-1)  # (P, L-1, 6)
        conf_w    = conf_logits[:, :-1].sigmoid()
        loss_contact = (vel_c * conf_w).mean()

        # --- Smoothness: velocity + acceleration on full translation ---
        loss_smooth = torch.zeros(1, device=device)
        if L > 1:
            vel = transl_cur[:, 1:] - transl_cur[:, :-1]   # (P, L-1, 3)
            loss_smooth = vel.pow(2).mean()
        if L > 2:
            acc = transl_cur[:, 2:] + transl_cur[:, :-2] - 2 * transl_cur[:, 1:-1]
            loss_smooth = loss_smooth + acc.pow(2).mean()

        loss = loss_kp_w * loss_kp + 1e3 * loss_contact + 0.25 * loss_smooth

        # --- SDF interpenetration (only in final sdf_iters steps) ---
        if _state["use_sdf"]:
            verts = fk_world_verts(
                p_cur,
                lhand_pose=lhand_anchor + lhand_delta,
                rhand_pose=rhand_anchor + rhand_delta,
                full_vertices=full_vertices,
            )  # (P, L, V, 3)
            loss_interpen = interpenetration_loss(verts, scene_ptr)
            loss = loss + loss_interpen_w * loss_interpen
            _last["interpen"] = loss_interpen.item()

        loss.backward()
        _last["kp"]      = loss_kp.item()
        _last["contact"] = loss_contact.item()
        _last["smooth"]  = loss_smooth.item() if isinstance(loss_smooth, torch.Tensor) else loss_smooth
        return loss

    with torch.enable_grad():
        pbar = tqdm(range(n_iters), desc="postprocess", leave=False)
        for step in pbar:
            _state["use_sdf"] = can_interpen and step >= sdf_start
            opt.step(closure)
            pbar.set_postfix(
                kp=f"{_last['kp']:.4f}",
                contact=f"{_last['contact']:.4f}",
                smooth=f"{_last['smooth']:.4f}",
                interpen=f"{_last['interpen']:.4f}" if _state["use_sdf"] else "n/a",
            )

    return {
        "transl":        transl_init + transl_delta.detach(),   # (P, L, 3)
        "global_orient": orient_init + orient_delta.detach(),   # (P, L, 3)
        "body_pose":     pose_init   + pose_delta.detach(),     # (P, L, 63)
    }

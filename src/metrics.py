from pathlib import Path

import torch
from einops import einsum, rearrange, repeat
from torchmetrics import Metric

from src.utils.postprocess.fk import fk_world_verts as _fk_world_verts
from src.utils.postprocess.interpen import interpenetration_metric as _interpen_metric

_FILES = Path(__file__).parent / "utils/files"
_SDF_VERT_IDS_PATH = str(_FILES / "smplx_sdf_vert_ids.npy")
_SDF_FACE_PATH     = str(_FILES / "smplx_sdf_faces_local.npy")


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

    points_c = einsum(Rt, points_h, "... j i, ... n i -> ... n j")  # (..., C, N, 3)

    return points_c


class SMPLMetric(Metric):
    def __init__(self, smplx) -> None:
        super().__init__()
        self.smplx = smplx

        # Initialize the metric state
        self.add_state("pa_mpjpe", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("mpjpe", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("pve", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("pve_t_sc", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("pve_t_sc_samples", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("mp_pa_mpjpe", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("inter_dist", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("accel", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("jitter", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("interpen_depth", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total_samples", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("accel_samples", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("jitter_samples", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total_sequences", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("mp_sequences", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(
        self,
        preds: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        ptr: torch.Tensor,
        Rt: torch.Tensor,
    ):
        m2mm = 1e3  # Convert meters to millimeters

        # Format preds and target to be compatible with smplx
        P, L = target["betas"].shape[:2]
        betas = repeat(preds["smplx"]["betas"], "p d-> p l d", l=L)
        global_orient = preds["smplx"]["global_orient"]
        body_pose = preds["smplx"]["body_pose"][..., : 21 * 3]
        transl = preds["camera"]["transl_w"]

        smplx_preds = {
            "betas": betas,
            "global_orient": global_orient,
            "body_pose": body_pose,
            "transl": transl,
        }

        smplx_target = {
            "betas": target["betas"],
            "global_orient": target["global_orient"],
            "body_pose": target["body_pose"].reshape(P, L, -1),
            "transl": target["transl"],
        }

        pred_verts, pred_j3d = self.smplx(**smplx_preds)
        target_verts, target_j3d = self.smplx(**smplx_target)

        # Select body-only joints (0-21): excludes jaw(22), eyes(23-24), hands(25-54)
        pred_j3d = pred_j3d[..., :22, :]
        target_j3d = target_j3d[..., :22, :]

        pred_verts = world_to_camera(pred_verts.unsqueeze(2), Rt)
        pred_j3d = world_to_camera(pred_j3d.unsqueeze(2), Rt)
        target_verts = world_to_camera(target_verts.unsqueeze(2), Rt)
        target_j3d = world_to_camera(target_j3d.unsqueeze(2), Rt)

        P, L, C = pred_j3d.shape[:3]
        self.total_samples += mask.sum()
        self.total_sequences += ptr.shape[0] - 1

        # Compute the Multi-Person metrics

        self.mp_pa_mpjpe += (
            self._compute_mp_pa_error(pred_j3d, target_j3d, mask, ptr) * m2mm
        )
        self.inter_dist += (
            self._compute_inter_dist(pred_j3d, target_j3d, mask, ptr) * m2mm
        )

        # SDF interpenetration metric (multi-person sequences only)
        is_multi_person = (int(ptr[1]) - int(ptr[0])) >= 2
        if is_multi_person:
            sdf_params = {
                "body_pose":    preds["smplx"]["body_pose"][..., :63],
                "betas":        preds["smplx"]["betas"],
                "global_orient": preds["smplx"]["global_orient"],
                "transl":       preds["camera"]["transl_w"],
            }
            sdf_verts = _fk_world_verts(sdf_params, vert_ids_path=_SDF_VERT_IDS_PATH)
            depth, n_mp = _interpen_metric(sdf_verts, ptr, face_idx_path=_SDF_FACE_PATH)
            self.interpen_depth += depth * m2mm
            self.mp_sequences += n_mp

        # Compute the single person metrics

        pred_j3d, target_j3d, pred_verts, target_verts = self._align_pelvis(
            pred_j3d, target_j3d, pred_verts, target_verts
        )

        accel_err, accel_valid = self._compute_accel_error(pred_j3d, target_j3d, mask)
        self.accel += accel_err.sum()
        self.accel_samples += accel_valid

        jitter_val, jitter_valid = self._compute_jitter(pred_j3d, mask)
        self.jitter += jitter_val.sum()
        self.jitter_samples += jitter_valid

        pred_j3d = pred_j3d[mask].clone()
        target_j3d = target_j3d[mask].clone()
        pred_verts = pred_verts[mask].clone()
        target_verts = target_verts[mask].clone()

        # self.total_samples += mask.sum()
        # assert mask.sum() == pred_j3d.shape[0], f"{mask.sum()} != {pred_j3d.shape[0]}"

        pa_pred_j3d = self._procrustes_align(pred_j3d, target_j3d)

        self.pa_mpjpe += self._compute_jpe(pa_pred_j3d, target_j3d).sum() * m2mm
        self.mpjpe += self._compute_jpe(pred_j3d, target_j3d).sum() * m2mm
        self.pve += self._compute_jpe(pred_verts, target_verts).sum() * m2mm

        # PVE-T-SC: per-vertex error in T-pose with scale correction (isolates shape)
        person_valid = mask.any(dim=(1, 2))
        self.pve_t_sc += self._compute_pve_t_sc(
            preds["smplx"]["betas"],
            target["betas"],
            mask,
        ) * m2mm
        self.pve_t_sc_samples += person_valid.sum()

    def compute(self):
        # Compute the final metric value

        return {
            "pa_mpjpe": self.pa_mpjpe / self.total_samples,
            "mpjpe": self.mpjpe / self.total_samples,
            "pve": self.pve / self.total_samples,
            "pve_t_sc": self.pve_t_sc / self.pve_t_sc_samples.clamp(min=1),
            "inter_dist": self.inter_dist / self.total_sequences,
            "mp_pa_mpjpe": self.mp_pa_mpjpe / self.total_sequences,
            "accel": self.accel / self.accel_samples.clamp(min=1),
            "jitter": self.jitter / self.jitter_samples.clamp(min=1) / 10,  # units: 10 m/s³
            "interpen_depth": self.interpen_depth / self.mp_sequences.clamp(min=1),
        }

    def _compute_jpe(self, preds: torch.Tensor, target: torch.Tensor):
        """
        Compute the Joint Position Error (JPE) between the predicted and target joint positions.

        Args:
            preds (torch.Tensor): Predicted joint positions of shape (B, N, 3).
            target (torch.Tensor): Target joint positions of shape (B, N, 3).

        Returns:
            torch.Tensor: JPE values of shape (B,).
        """
        return torch.sqrt(((preds - target) ** 2).sum(dim=-1)).mean(dim=-1)

    def _align_pelvis(self, pred_j3d, target_j3d, pred_verts, target_verts):
        """
        Align the pelvis of the predicted and target joint positions.

        Args:
            pred_j3d (torch.Tensor): Predicted joint positions of shape (..., N, 3).
            target_j3d (torch.Tensor): Target joint positions of shape (..., N, 3).
            pred_verts (torch.Tensor): Predicted vertex positions of shape (..., V, 3).
            target_verts (torch.Tensor): Target vertex positions of shape (..., V, 3).

        Returns:
            list[torch.Tensor]: Aligned inputs with the same shape.
        """
        # Pelvis = joint 0 in SMPLX ordering
        pred_pelvis = pred_j3d[..., [0], :].clone()
        target_pelvis = target_j3d[..., [0], :].clone()

        pred_j3d -= pred_pelvis
        target_j3d -= target_pelvis
        pred_verts -= pred_pelvis
        target_verts -= target_pelvis

        return pred_j3d, target_j3d, pred_verts, target_verts

    def _procrustes_align(self, pred_j3d, target_j3d):
        """
        Perform Procrustes alignment on the predicted and target joint positions.

        Args:
            pred_j3d (torch.Tensor): Predicted joint positions of shape (B, N, 3).
            target_j3d (torch.Tensor): Target joint positions of shape (B, N, 3).

        Returns:
            torch.Tensor: Aligned predicted joint positions.
        """
        transposed = False
        if pred_j3d.shape[0] != 3 and pred_j3d.shape[0] != 2:
            pred_j3d = pred_j3d.permute(0, 2, 1)
            target_j3d = target_j3d.permute(0, 2, 1)
            transposed = True
        assert target_j3d.shape[1] == pred_j3d.shape[1]

        # 1. Remove mean.
        pred_mean = pred_j3d.mean(dim=-1, keepdim=True)
        target_mean = target_j3d.mean(dim=-1, keepdim=True)
        center_pred = pred_j3d - pred_mean
        center_target = target_j3d - target_mean

        # 2. Compute variance of X1 used for scale.
        center_variance = torch.sum(center_pred**2, dim=1).sum(dim=1)

        # 3. The outer product of the centered preds and targets.
        K = center_pred.bmm(center_target.permute(0, 2, 1))

        # 4. Solution that Maximizes trace(R'K) is R=U*V', where U, V are
        # singular vectors of K.
        U, s, V = torch.svd(K)

        # Construct Z that fixes the orientation of R to get det(R)=1.
        Z = torch.eye(U.shape[1], device=pred_j3d.device).unsqueeze(0)
        Z = Z.repeat(U.shape[0], 1, 1)
        Z[:, -1, -1] *= torch.sign(torch.det(U.bmm(V.permute(0, 2, 1))))

        # Construct R.
        R = V.bmm(Z.bmm(U.permute(0, 2, 1)))

        # 5. Recover scale.
        scale = (
            torch.cat([torch.trace(x).unsqueeze(0) for x in R.bmm(K)]) / center_variance
        )

        # 6. Recover translation.
        t = target_mean - (scale.unsqueeze(-1).unsqueeze(-1) * (R.bmm(pred_mean)))

        # 7. Error:
        pred_j3d_aligned = scale.unsqueeze(-1).unsqueeze(-1) * R.bmm(pred_j3d) + t

        if transposed:
            pred_j3d_aligned = pred_j3d_aligned.permute(0, 2, 1)

        return pred_j3d_aligned

    def _compute_accel_error(
        self,
        pred_j3d: torch.Tensor,
        target_j3d: torch.Tensor,
        mask: torch.Tensor,
        fps: int = 30,
    ):
        """
        Use [i-1, i, i+1] to compute acc at frame_i. The acceleration error:
            1/(n-2) \sum_{i=1}^{n-1} X_{i-1} - 2X_i + X_{i+1}
        A frame's acceleration is valid only when frames [i-1, i, i+1] are all valid.

        Args:
            pred_j3d: (P, L, C, J, 3) predicted joints in camera coordinates.
            target_j3d: (P, L, C, J, 3) target joints in camera coordinates.
            mask: (P, L, C) boolean mask for valid camera-frame pairs.
            fps: Frames per second for scaling.

        Returns:
            normed: Masked acceleration error tensor.
            n_valid: Number of valid acceleration entries (scalar tensor).
        """
        # Derive temporal mask (P, L) — a frame is valid if any camera is valid
        temporal_mask = mask.any(dim=-1)  # (P, L)

        # (P, L, C, J, 3) -> (P, L-2, C, J)
        accel_gt = target_j3d[:, :-2] - 2 * target_j3d[:, 1:-1] + target_j3d[:, 2:]
        accel_pred = pred_j3d[:, :-2] - 2 * pred_j3d[:, 1:-1] + pred_j3d[:, 2:]
        normed = torch.linalg.norm(accel_pred - accel_gt, dim=-1).mean(
            dim=-1
        )  # (P, L-2, C)

        if fps is not None:
            normed = normed * fps**2

        # Build 3-frame validity window: frame i is valid if i-1, i, i+1 are all valid
        valid_accel = (
            temporal_mask[:, :-2] & temporal_mask[:, 1:-1] & temporal_mask[:, 2:]
        )  # (P, L-2)
        # Expand to camera dim
        valid_accel = valid_accel.unsqueeze(-1).expand_as(normed)  # (P, L-2, C)

        # Zero out invalid entries
        normed = normed * valid_accel
        n_valid = valid_accel.sum()

        return normed, n_valid

    def _compute_jitter(
        self,
        pred_j3d: torch.Tensor,
        mask: torch.Tensor,
        fps: int = 30,
    ):
        """Jerk (3rd derivative) magnitude of predicted joints, measuring temporal smoothness.

        A frame's jitter is valid only when frames [i-1, i, i+1, i+2] are all valid.

        Args:
            pred_j3d: (P, L, C, J, 3) predicted joints in camera coordinates.
            mask: (P, L, C) boolean mask for valid camera-frame pairs.
            fps: Frames per second for scaling.

        Returns:
            normed: Jitter tensor (P, L-3, C), zeroed where invalid.
            n_valid: Number of valid jitter entries (scalar tensor).
        """
        temporal_mask = mask.any(dim=-1)  # (P, L)

        # 3rd-order finite difference: J[t+3] - 3*J[t+2] + 3*J[t+1] - J[t]
        jerk = (
            pred_j3d[:, 3:]
            - 3 * pred_j3d[:, 2:-1]
            + 3 * pred_j3d[:, 1:-2]
            - pred_j3d[:, :-3]
        )  # (P, L-3, C, J, 3)
        normed = torch.linalg.norm(jerk, dim=-1).mean(dim=-1)  # (P, L-3, C)

        if fps is not None:
            normed = normed * fps**3

        valid_jitter = (
            temporal_mask[:, :-3]
            & temporal_mask[:, 1:-2]
            & temporal_mask[:, 2:-1]
            & temporal_mask[:, 3:]
        )  # (P, L-3)
        valid_jitter = valid_jitter.unsqueeze(-1).expand_as(normed)  # (P, L-3, C)

        normed = normed * valid_jitter
        n_valid = valid_jitter.sum()

        return normed, n_valid

    def _compute_pve_t_sc(
        self,
        pred_betas: torch.Tensor,
        target_betas: torch.Tensor,
        mask: torch.Tensor,
    ):
        """Per-vertex error in T-pose with scale correction to isolate shape accuracy.

        Computes T-pose vertices for predicted and target betas (zero pose), aligns
        them to a common origin (mean vertex), applies optimal isotropic scale correction
        to the prediction, then computes mean per-vertex L2 error.

        Args:
            pred_betas: (P, num_betas) predicted shape parameters.
            target_betas: (P, L, num_betas) target shape parameters (only first frame used).
            mask: (P, L, C) boolean mask; used to derive per-person validity.

        Returns:
            Scalar — sum of PVE-T-SC (mm, after m2mm is applied by caller) over valid people.
        """
        P = pred_betas.shape[0]
        device = pred_betas.device

        # Use per-person validity: a person is valid if they have at least one valid frame
        person_valid = mask.any(dim=(1, 2))  # (P,)

        if not person_valid.any():
            return pred_betas.new_zeros(1).squeeze()

        # Build zero-pose inputs for SMPL-X T-pose computation
        zero_go = pred_betas.new_zeros(P, 3)         # (P, 3)
        zero_bp = pred_betas.new_zeros(P, 21 * 3)    # (P, 63)

        # target_betas may be (P, L, D); use first valid frame's betas per person
        if target_betas.dim() == 3:
            target_betas_p = target_betas[:, 0, :]   # (P, D)
        else:
            target_betas_p = target_betas             # (P, D)

        pred_betas_p = pred_betas  # already (P, D)

        # Forward pass with zero pose to get T-pose vertices
        pred_tpose, _ = self.smplx(
            body_pose=zero_bp,
            betas=pred_betas_p,
            global_orient=zero_go,
        )  # (P, V, 3)
        target_tpose, _ = self.smplx(
            body_pose=zero_bp,
            betas=target_betas_p,
            global_orient=zero_go,
        )  # (P, V, 3)

        # Center both at their mean vertex
        pred_tpose = pred_tpose - pred_tpose.mean(dim=1, keepdim=True)
        target_tpose = target_tpose - target_tpose.mean(dim=1, keepdim=True)

        # Optimal isotropic scale: s* = argmin ||s*P - T||² = <P,T>/<P,P>
        pred_flat = pred_tpose[person_valid].reshape(person_valid.sum(), -1)  # (P', V*3)
        tgt_flat = target_tpose[person_valid].reshape(person_valid.sum(), -1)
        scale = (pred_flat * tgt_flat).sum(dim=-1) / (pred_flat * pred_flat).sum(dim=-1).clamp(min=1e-8)

        pred_scaled = scale[:, None, None] * pred_tpose[person_valid]  # (P', V, 3)
        target_valid = target_tpose[person_valid]

        error = torch.sqrt(((pred_scaled - target_valid) ** 2).sum(dim=-1)).mean(dim=-1)  # (P',)
        return error.sum()

    def _compute_inter_dist(
        self,
        pred_j3d: torch.Tensor,
        target_j3d: torch.Tensor,
        mask: torch.Tensor,
        ptr: torch.Tensor,
    ):
        # Derive temporal mask (P, L) — a frame is valid if any camera is valid
        temporal_mask = mask.any(dim=-1)  # (P, L)

        mean_dist = 0.0
        n_seq = ptr.shape[0] - 1

        for i in range(n_seq):
            start = ptr[i].item()
            end = ptr[i + 1].item()

            # Select only people from the current sequence
            pred_joints = pred_j3d[start:end]
            gt_joints = target_j3d[start:end]
            seq_mask = temporal_mask[start:end]  # (P_seq, L)

            gt_root = gt_joints[..., [0], :]
            pred_root = pred_joints[..., [0], :]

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

            # Mask: a frame is valid for inter-distance if all people are valid
            # seq_mask: (P_seq, L) -> frame_valid: (L,) where all people must be valid
            frame_valid = seq_mask.all(dim=0)  # (L,)
            dist_diff = (
                gt_root_distance - pred_root_distance
            ).abs()  # (L, C, P_seq, P_seq)

            if frame_valid.any():
                mean_dist += dist_diff[frame_valid].mean()

        return mean_dist

    def _compute_mp_pa_error(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
        mask: torch.Tensor,
        ptr: torch.Tensor,
    ):
        """
        Compute the Multi-Person Procrustes Alignment Mean Per Joint Projection Error (MP-PA-MPJPE).

        Args:
            pred (torch.Tensor): Predicted joint positions of shape (P, L, C, J, 3).
            gt (torch.Tensor): Target joint positions of shape (P, L, C, J, 3).
            mask (torch.Tensor): Boolean mask of shape (P, L, C).
            ptr (torch.Tensor): Sequence boundary pointers.

        Returns:
            Scalar MP-PA-MPJPE value (summed across sequences).
        """

        mp_pa_mpjpe = 0.0
        n_seq = ptr.shape[0] - 1

        for i in range(n_seq):
            start = ptr[i].item()
            end = ptr[i + 1].item()

            # Select only people from the current sequence
            pred_seq = pred[start:end]
            gt_seq = gt[start:end]
            seq_mask = mask[start:end]  # (P_seq, L, C)

            # Rearrange so the procrustes applies over all the people's joints in the same frame
            P, L, C, J, V = pred_seq.shape
            pred_seq = rearrange(
                pred_seq, "p l c j v -> (l c) (p j) v", p=P, j=J, v=V, c=C
            )
            gt_seq = rearrange(gt_seq, "p l c j v -> (l c) (p j) v", p=P, j=J, v=V, c=C)

            # Build valid frame-camera mask: a (l, c) entry is valid only if ALL people are valid
            # seq_mask: (P_seq, L, C) -> frame_cam_valid: (L, C)
            frame_cam_valid = seq_mask.all(dim=0)  # (L, C)
            valid_flat = rearrange(frame_cam_valid, "l c -> (l c)")  # (L*C,)

            if valid_flat.any():
                pred_valid = pred_seq[valid_flat]
                gt_valid = gt_seq[valid_flat]

                # Compute MP-PA-MPJPE
                pa_pred_joints = self._procrustes_align(pred_valid, gt_valid)
                mp_pa_mpjpe += self._compute_jpe(pa_pred_joints, gt_valid).mean()

        return mp_pa_mpjpe


class MuPoTSMetric(Metric):
    def __init__(self) -> None:
        super().__init__()

        self.MUPOTS_MASK = torch.tensor(
            [1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=torch.bool
        )

        # Initialize the metric state
        self.add_state("pa_mpjpe", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("mpjpe", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("mp_pa_mpjpe", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("inter_dist", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("accel", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total_samples", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("accel_samples", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total_sequences", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(
        self,
        pred_joints: torch.Tensor,
        gt_joints: torch.Tensor,
        ptr: torch.Tensor,
    ):
        m2mm = 1e3  # Convert meters to millimeters

        self.total_samples += pred_joints.shape[0] * pred_joints.shape[1]  # P * L
        self.total_sequences += ptr.shape[0] - 1

        # Remove eyes/ears joints that are not present in MuPoTS
        pred_joints = pred_joints[..., self.MUPOTS_MASK, :]
        gt_joints = gt_joints[..., self.MUPOTS_MASK, :] / 1000  # Convert to meters

        # Multi-Person metrics
        self.mp_pa_mpjpe += (
            self._compute_mp_pa_error(pred_joints, gt_joints, ptr) * m2mm
        )
        self.inter_dist += self._compute_inter_dist(pred_joints, gt_joints, ptr) * m2mm

        # Align pelvis to compute Single-Person metrics
        pred_joints, gt_joints = self._align_pelvis(pred_joints, gt_joints)

        self.accel += self._compute_accel_error(pred_joints, gt_joints).sum()

        pred_joints = rearrange(pred_joints, "p l j v -> (p l) j v")
        gt_joints = rearrange(gt_joints, "p l j v -> (p l) j v")

        pa_pred_joints = self._procrustes_align(pred_joints, gt_joints)
        self.pa_mpjpe += self._compute_jpe(pa_pred_joints, gt_joints).sum() * m2mm
        self.mpjpe += self._compute_jpe(pred_joints, gt_joints).sum() * m2mm

    def compute(self):
        # Compute the final metric value

        return {
            "pa_mpjpe": self.pa_mpjpe / self.total_samples,
            "mpjpe": self.mpjpe / self.total_samples,
            "inter_dist": self.inter_dist / self.total_sequences,
            "mp_pa_mpjpe": self.mp_pa_mpjpe / self.total_sequences,
            "accel": self.accel / self.total_samples,
        }

    def _compute_jpe(self, preds: torch.Tensor, target: torch.Tensor):
        """
        Compute the Joint Position Error (JPE) between the predicted and target joint positions.

        Args:
            preds (torch.Tensor): Predicted joint positions of shape (B, N, 3).
            target (torch.Tensor): Target joint positions of shape (B, N, 3).

        Returns:
            torch.Tensor: JPE values of shape (B,).
        """
        return torch.sqrt(((preds - target) ** 2).sum(dim=-1)).mean(dim=-1)

    def _align_pelvis(self, pred_j3d, target_j3d):
        """
        Align the pelvis of the predicted and target joint positions.

        Args:
            pred_j3d (torch.Tensor): Predicted joint positions of shape (..., N, 3).
            target_j3d (torch.Tensor): Target joint positions of shape (..., N, 3).

        Returns:
            list[torch.Tensor]: Aligned inputs with the same shape.
        """
        # Compute the pelvis translation vector
        pelvis_id = [7, 8]
        pred_pelvis = pred_j3d[..., pelvis_id, :].mean(dim=-2, keepdim=True).clone()
        target_pelvis = target_j3d[..., pelvis_id, :].mean(dim=-2, keepdim=True).clone()

        pred_j3d -= pred_pelvis
        target_j3d -= target_pelvis

        return pred_j3d, target_j3d

    def _procrustes_align(self, pred_j3d, target_j3d):
        """
        Perform Procrustes alignment on the predicted and target joint positions.

        Args:
            pred_j3d (torch.Tensor): Predicted joint positions of shape (B, N, 3).
            target_j3d (torch.Tensor): Target joint positions of shape (B, N, 3).

        Returns:
            torch.Tensor: Aligned predicted joint positions.
        """
        transposed = False
        if pred_j3d.shape[0] != 3 and pred_j3d.shape[0] != 2:
            pred_j3d = pred_j3d.permute(0, 2, 1)
            target_j3d = target_j3d.permute(0, 2, 1)
            transposed = True
        assert target_j3d.shape[1] == pred_j3d.shape[1]

        # 1. Remove mean.
        pred_mean = pred_j3d.mean(dim=-1, keepdim=True)
        target_mean = target_j3d.mean(dim=-1, keepdim=True)
        center_pred = pred_j3d - pred_mean
        center_target = target_j3d - target_mean

        # 2. Compute variance of X1 used for scale.
        center_variance = torch.sum(center_pred**2, dim=1).sum(dim=1)

        # 3. The outer product of the centered preds and targets.
        K = center_pred.bmm(center_target.permute(0, 2, 1))

        # 4. Solution that Maximizes trace(R'K) is R=U*V', where U, V are
        # singular vectors of K.
        U, s, V = torch.svd(K)

        # Construct Z that fixes the orientation of R to get det(R)=1.
        Z = torch.eye(U.shape[1], device=pred_j3d.device).unsqueeze(0)
        Z = Z.repeat(U.shape[0], 1, 1)
        Z[:, -1, -1] *= torch.sign(torch.det(U.bmm(V.permute(0, 2, 1))))

        # Construct R.
        R = V.bmm(Z.bmm(U.permute(0, 2, 1)))

        # 5. Recover scale.
        scale = (
            torch.cat([torch.trace(x).unsqueeze(0) for x in R.bmm(K)]) / center_variance
        )

        # 6. Recover translation.
        t = target_mean - (scale.unsqueeze(-1).unsqueeze(-1) * (R.bmm(pred_mean)))

        # 7. Error:
        pred_j3d_aligned = scale.unsqueeze(-1).unsqueeze(-1) * R.bmm(pred_j3d) + t

        if transposed:
            pred_j3d_aligned = pred_j3d_aligned.permute(0, 2, 1)

        return pred_j3d_aligned

    def _compute_accel_error(
        self,
        pred_j3d: torch.Tensor,
        target_j3d: torch.Tensor,
        fps: int = 30,
    ):
        """
        Use [i-1, i, i+1] to compute acc at frame_i. The acceleration error:
            1/(n-2) \sum_{i=1}^{n-1} X_{i-1} - 2X_i + X_{i+1}
        Note that for each frame that is not visible, three entries(-1, 0, +1) in the
        acceleration error will be zero'd out.
        Args:
            joints_gt : (F, J, 3)
            joints_pred : (F, J, 3)
            valid_mask : (F)
        Returns:
            error_accel (F-2) when valid_mask is None, else (F'), F' <= F-2
        """
        # (F, J, 3) -> (F-2) per-joint
        accel_gt = target_j3d[:, :-2] - 2 * target_j3d[:, 1:-1] + target_j3d[:, 2:]
        accel_pred = pred_j3d[:, :-2] - 2 * pred_j3d[:, 1:-1] + pred_j3d[:, 2:]
        normed = torch.linalg.norm(accel_pred - accel_gt, dim=-1).mean(dim=-1)

        if fps is not None:
            normed = normed * fps**2

        # invis = ~torch.ones_like(normed, dtype=torch.bool)
        # invis1 = torch.roll(invis, -1)
        # invis2 = torch.roll(invis, -2)
        # new_invis = torch.logical_or(invis, torch.logical_or(invis1, invis2))[:-2]
        # new_vis = torch.logical_not(new_invis)
        # if new_vis.sum() == 0:
        #     print("Warning!!! no valid acceleration error to compute.")

        return normed

    def _compute_inter_dist(
        self, pred_j3d: torch.Tensor, target_j3d: torch.Tensor, ptr: torch.Tensor
    ):
        mean_dist = 0.0
        n_seq = ptr.shape[0] - 1

        for i in range(n_seq):
            start = ptr[i].item()
            end = ptr[i + 1].item()

            # Select only people from the current sequence
            pred_joints = pred_j3d[start:end]
            gt_joints = target_j3d[start:end]

            gt_root = gt_joints[..., [7, 8], :].mean(-2, keepdim=True)
            pred_root = pred_joints[..., [7, 8], :].mean(-2, keepdim=True)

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

            mean_dist += (gt_root_distance - pred_root_distance).abs().mean()

        return mean_dist

    def _compute_mp_pa_error(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
        ptr: torch.Tensor,
    ):
        """
        Compute the Multi-Person Procrustes Alignment Mean Per Joint Projection Error (MP-PA-MPJPE).

        Args:
            preds (torch.Tensor): Predicted joint positions of shape (P, 3, 3).
            gt (torch.Tensor): Target joint positions of shape (P, L, 3).

        Returns:
            tuple: MP-PA-MPJPE values.
        """

        mp_pa_mpjpe = 0.0
        n_seq = ptr.shape[0] - 1

        for i in range(n_seq):
            start = ptr[i].item()
            end = ptr[i + 1].item()

            # Select only people from the current sequence
            pred_seq = pred[start:end]
            gt_seq = gt[start:end]

            # Rearrange so the procustres applies over all the people's joints in the same frame
            P, L, C, J, V = pred_seq.shape
            pred_seq = rearrange(
                pred_seq, "p l c j v -> l c (p j) v", p=P, j=J, v=V, c=C
            )
            gt_seq = rearrange(gt_seq, "p l c j v -> l c (p j) v", p=P, j=J, v=V, c=C)

            # TODO: Apply masking

            # Compute MP-PA-MPJPE
            pa_pred_joints = self._procrustes_align(pred_seq, gt_seq)
            mp_pa_mpjpe += self._compute_jpe(pa_pred_joints, gt_seq).mean()

        return mp_pa_mpjpe

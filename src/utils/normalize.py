from typing import Optional

import torch
from pytorch3d.transforms import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)

from src.utils.geo import get_local_transl_vel


class Normalizer:
    def __init__(
        self, device: str, stats_path: Optional[str] = "src/utils/files/bedlam_stats.pt"
    ):
        self.stats = torch.load(stats_path)
        for param in self.stats.keys():
            self.stats[param]["mean"] = self.stats[param]["mean"].to(device)
            self.stats[param]["std"] = self.stats[param]["std"].to(device)

    def normalize(
        self,
        smpl_params_c: dict,
        smpl_params_w: dict,
        R_c2gv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Normalizes the SMPL parameters and camera rotation to a standard format.
        Args:
            smpl_params_c (dict): SMPL parameters in camera coordinates.
            smpl_params_w (dict): SMPL parameters in world coordinates.
            R_c2gv (torch.Tensor): Rotation matrix from camera to global view coordinates.
        Returns:
            tuple: Normalized pose and betas.
        """

        P, L, C = smpl_params_c["body_pose"].shape[:3]

        # Transform all camera parameters to 6D rotation format
        body_pose = smpl_params_c["body_pose"].reshape(P, L, C, 21, 3)
        body_pose = matrix_to_rotation_6d(axis_angle_to_matrix(body_pose)).flatten(
            -2
        )  # (P, L, C, J*6)

        global_orient_c = axis_angle_to_matrix(smpl_params_c["global_orient"])
        global_orient_gv = R_c2gv @ global_orient_c  # (P, L, C, 3, 3)

        global_orient_c = matrix_to_rotation_6d(global_orient_c)  # (P, L, C, 6)
        global_orient_gv = matrix_to_rotation_6d(global_orient_gv)  # (P, L, C, 6)

        betas = smpl_params_c["betas"]

        # Compute local translational velocity
        local_transl_vel = (
            get_local_transl_vel(
                smpl_params_w["transl"], smpl_params_w["global_orient"]
            )
            .reshape(P, L, 1, -1)
            .expand(-1, -1, C, -1)
        )

        # Finally apply normalization

        params = {
            "body_pose": body_pose,
            "betas": betas,
            "global_orient_c": global_orient_c,
            "global_orient_gv": global_orient_gv,
            "local_transl_vel": local_transl_vel,
        }

        for k, v in params.items():
            params[k] = (v - self.stats[k]["mean"]) / self.stats[k]["std"]

        # Create pose as a concat of body_pose, global_orient_c, global_orient_gv, and local_transl_vel
        pose = torch.cat(
            [
                params["body_pose"],
                params["global_orient_c"],
                params["global_orient_gv"],
                params["local_transl_vel"],
            ],
            dim=-1,
        )

        return pose, params["betas"]

    def denormalize(self, pose: torch.Tensor, betas: torch.Tensor) -> dict:
        """
        Denormalizes the pose and betas parameters after the model output.
        Accepts pose in 6D rotation format, returns it in axis-angle format.

        Args:
            pose (torch.Tensor): Normalized pose parameters of dimension (B, L, C).
            betas (torch.Tensor): Normalized shape parameters of dimension (B, L, 10).
        Returns:
            dict: Denormalized pose and shape parameters.
        """

        P, L, C = pose.shape[:3]

        # Denormalize pose in 6D rotation format
        body_pose = (
            pose[..., :126] * self.stats["body_pose"]["std"]
            + self.stats["body_pose"]["mean"]
        )
        global_orient_c = (
            pose[..., 126:132] * self.stats["global_orient_c"]["std"]
            + self.stats["global_orient_c"]["mean"]
        )
        global_orient_gv = (
            pose[..., 132:138] * self.stats["global_orient_gv"]["std"]
            + self.stats["global_orient_gv"]["mean"]
        )
        local_transl_vel = (
            pose[..., 138:141] * self.stats["local_transl_vel"]["std"]
            + self.stats["local_transl_vel"]["mean"]
        )
        betas = betas * self.stats["betas"]["std"] + self.stats["betas"]["mean"]

        body_pose = matrix_to_axis_angle(
            rotation_6d_to_matrix(body_pose.reshape(P, L, C, -1, 6))
        ).flatten(-2)  # (P, L, C, J*3)

        global_orient_c = matrix_to_axis_angle(rotation_6d_to_matrix(global_orient_c))
        global_orient_gv = matrix_to_axis_angle(rotation_6d_to_matrix(global_orient_gv))

        return {
            "body_pose": body_pose,
            "global_orient": global_orient_c,
            "global_orient_gv": global_orient_gv,
            "local_transl_vel": local_transl_vel,
            "betas": betas,
        }

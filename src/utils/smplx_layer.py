"""SMPLXLayer: Full-featured SMPLX wrapper with arbitrary dimension support.

Wraps the official `smplx` library to handle inputs with arbitrary leading
dimensions (e.g. P, L, C, ...) by flattening before the forward pass and
reshaping outputs back. Supports all SMPLX parameters including expression,
hand poses, jaw, and eye poses.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum
from pytorch3d.transforms import axis_angle_to_matrix

PROJ_ROOT = Path(__file__).parent.parent.parent.resolve()


def batch_rigid_transform_v2(rot_mats, joints, parents):
    """
    Args:
        rot_mats: (*, J, 3, 3)
        joints: (*, J, 3)
    """
    # check shape, since sometimes beta has shape=1
    rot_mats_shape_prefix = rot_mats.shape[:-3]
    if rot_mats_shape_prefix != joints.shape[:-2]:
        joints = joints.expand(*rot_mats_shape_prefix, -1, -1)

    rel_joints = joints.clone()
    rel_joints[..., 1:, :] -= joints[..., parents[1:], :]
    transforms_mat = torch.cat(
        [rot_mats, rel_joints[..., :, None]], dim=-1
    )  # (*, J, 3, 4)
    transforms_mat = F.pad(transforms_mat, [0, 0, 0, 1], value=0.0)
    transforms_mat[..., 3, 3] = 1.0  # (*, J, 4, 4)

    transform_chain = [transforms_mat[..., 0, :, :]]
    for i in range(1, parents.shape[0]):
        curr_res = torch.matmul(
            transform_chain[parents[i]], transforms_mat[..., i, :, :]
        )
        transform_chain.append(curr_res)

    transforms = torch.stack(transform_chain, dim=-3)  # (*, J, 4, 4)

    posed_joints = transforms[..., :3, 3].clone()
    rel_transforms = transforms.clone()
    rel_transforms[..., :3, 3] -= einsum(
        transforms[..., :3, :3], joints, "... j c d, ... j d -> ... j c"
    )
    return posed_joints, rel_transforms


class SMPLXLayer(nn.Module):
    """Efficient full-featured SMPLX model computing key vertices (or full vertices).

    Like SmplxLite, this performs custom LBS with per-vertex buffers subsetted
    to 437 vertices at init time (if full_vertices=False). Unlike SmplxLite, this supports all SMPLX
    parameters: expression, hand poses, jaw, and eye poses.

    All inputs support arbitrary leading dimensions (*, param_dim) via einops.

    Args:
        model_path: Path to the directory containing SMPLX_NEUTRAL.npz.
        gender: Gender of the model ('neutral', 'male', 'female').
        num_betas: Number of shape parameters (default 10).
        num_expression: Number of expression parameters (default 10).

    Returns (from forward):
        vertices: (*, 437 or 10475, 3) — key body vertices
    """

    def __init__(
        self,
        model_path=PROJ_ROOT / "body_models/smplx",
        gender: str = "neutral",
        num_betas: int = 10,
        num_expression: int = 10,
        full_vertices: bool = False,
        vert_ids_path: str | None = None,
    ):
        super().__init__()

        import numpy as np
        from smplx.utils import Struct, to_np, to_tensor

        # Load model data
        model_path = Path(model_path)
        if model_path.is_dir():
            smplx_path = model_path / f"SMPLX_{gender.upper()}.npz"
        else:
            smplx_path = model_path
        assert smplx_path.exists(), f"SMPLX model not found: {smplx_path}"
        data_struct = Struct(**np.load(smplx_path, allow_pickle=True))

        self.faces = data_struct.f  # (F, 3) — numpy, for rendering

        # --- Vertex subsetting ---
        if vert_ids_path is not None:
            vert_ids = torch.from_numpy(np.load(vert_ids_path).astype(np.int64))
        elif full_vertices:
            v_num = data_struct.v_template.shape[0]
            vert_ids = torch.arange(v_num)
        else:
            vert_ids = torch.load(PROJ_ROOT / "src/utils/files/smplx_verts437.pt", weights_only=True)
        self.register_buffer("vert_ids", vert_ids, persistent=False)

        # --- Per-vertex buffers (subsetted to 437) ---
        v_template_full = to_tensor(to_np(data_struct.v_template)).float()
        self.register_buffer("v_template", v_template_full[vert_ids].clone(), False)

        # Shape blend shapes: first num_betas columns
        shapedirs_full = to_tensor(
            to_np(data_struct.shapedirs)
        ).float()  # (10475, 3, 400)
        self.register_buffer(
            "shapedirs", shapedirs_full[vert_ids, :, :num_betas].clone(), False
        )  # (437, 3, num_betas)

        # Expression blend shapes: columns 300:300+num_expression
        self.register_buffer(
            "expr_dirs",
            shapedirs_full[vert_ids, :, 300 : 300 + num_expression].clone(),
            False,
        )  # (437, 3, num_expression)
        del shapedirs_full

        # Pose blend shapes: (54*9, V, 3) transposed for einsum
        posedirs_full = to_tensor(
            to_np(data_struct.posedirs)
        ).float()  # (10475, 3, 486)
        posedirs_full = posedirs_full.permute(2, 0, 1)  # (486, 10475, 3)
        self.register_buffer(
            "posedirs", posedirs_full[:, vert_ids, :].clone(), False
        )  # (486, 437, 3)
        del posedirs_full

        # LBS weights
        lbs_weights_full = to_tensor(to_np(data_struct.weights)).float()  # (10475, 55)
        self.register_buffer(
            "lbs_weights", lbs_weights_full[vert_ids].clone(), False
        )  # (437, 55)
        del lbs_weights_full

        # --- Joint buffers (full, not subsetted) ---
        J_regressor = to_tensor(to_np(data_struct.J_regressor)).float()  # (55, 10475)
        parents = to_tensor(to_np(data_struct.kintree_table[0])).long()
        parents[0] = -1
        self.register_buffer("parents", parents, False)

        # Precompute J_template and J_shapedirs for fast skeleton computation
        J_template = J_regressor @ v_template_full  # (55, 3)
        shapedirs_betas = to_tensor(
            to_np(data_struct.shapedirs[:, :, :num_betas])
        ).float()
        J_shapedirs = torch.einsum(
            "jv, vcd -> jcd", J_regressor, shapedirs_betas
        )  # (55, 3, num_betas)
        self.register_buffer("J_template", J_template, False)
        self.register_buffer("J_shapedirs", J_shapedirs, False)

        # --- Hand mean poses ---
        self.register_buffer(
            "left_hand_mean", to_tensor(data_struct.hands_meanl).float(), False
        )  # (45,)
        self.register_buffer(
            "right_hand_mean", to_tensor(data_struct.hands_meanr).float(), False
        )  # (45,)

        self.num_betas = num_betas
        self.num_expression = num_expression

    def get_skeleton(self, betas):
        """Compute joint locations from shape parameters.

        Args:
            betas: (*, num_betas)
        Returns:
            joints: (*, 55, 3)
        """
        return self.J_template + einsum(
            betas, self.J_shapedirs, "... k, j c k -> ... j c"
        )

    def forward(
        self,
        body_pose: torch.Tensor,
        betas: torch.Tensor,
        global_orient: torch.Tensor,
        transl: torch.Tensor = None,
        expression: torch.Tensor = None,
        left_hand_pose: torch.Tensor = None,
        right_hand_pose: torch.Tensor = None,
        jaw_pose: torch.Tensor = None,
        leye_pose: torch.Tensor = None,
        reye_pose: torch.Tensor = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run SMPLX forward pass.

        All inputs support arbitrary leading dimensions (*, param_dim).

        Args:
            body_pose: (*, 63) — 21 body joint rotations in axis-angle
            betas: (*, num_betas) — shape parameters
            global_orient: (*, 3) — root orientation in axis-angle
            transl: (*, 3) — translation (optional)
            expression: (*, num_expression) — expression coefficients (optional)
            left_hand_pose: (*, 45) — left hand pose in axis-angle (optional)
            right_hand_pose: (*, 45) — right hand pose in axis-angle (optional)
            jaw_pose: (*, 3) — jaw pose in axis-angle (optional)
            leye_pose: (*, 3) — left eye pose in axis-angle (optional)
            reye_pose: (*, 3) — right eye pose in axis-angle (optional)

        Returns:
            vertices: (*, 437 or 10475, 3)
            joints: (*, 55, 3) — SMPLX FK joints
        """

        # --- 1. Build full pose (55 joints × 3) ---
        # Default missing optional params
        if jaw_pose is None:
            jaw_pose = body_pose.new_zeros(*body_pose.shape[:-1], 3)
        if leye_pose is None:
            leye_pose = body_pose.new_zeros(*body_pose.shape[:-1], 3)
        if reye_pose is None:
            reye_pose = body_pose.new_zeros(*body_pose.shape[:-1], 3)
        if left_hand_pose is None:
            left_hand_pose = self.left_hand_mean.expand(*body_pose.shape[:-1], -1)
        if right_hand_pose is None:
            right_hand_pose = self.right_hand_mean.expand(*body_pose.shape[:-1], -1)

        # SMPLX joint order: global(1) + body(21) + jaw(1) + leye(1) + reye(1)
        #                    + left_hand(15) + right_hand(15) = 55
        full_pose = torch.cat(
            [
                global_orient,
                body_pose,
                jaw_pose,
                leye_pose,
                reye_pose,
                left_hand_pose,
                right_hand_pose,
            ],
            dim=-1,
        )  # (*, 165)

        rot_mats = axis_angle_to_matrix(
            full_pose.reshape(*full_pose.shape[:-1], 55, 3)
        )  # (*, 55, 3, 3)
        del full_pose

        # --- 2. Forward Kinematics (55 joints, not per-vertex) ---
        J = self.get_skeleton(betas)  # (*, 55, 3)
        posed_joints, A = batch_rigid_transform_v2(
            rot_mats, J, self.parents
        )  # (*, 55, 3), (*, 55, 4, 4)

        # --- 3. Canonical v_posed ---
        # Pose blend shapes
        pose_feature = rot_mats[..., 1:, :, :] - rot_mats.new(
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        )
        pose_feature = pose_feature.reshape(
            *pose_feature.shape[:-3], -1
        )  # (*, 54*9 = 486)

        v_posed = (
            self.v_template
            + einsum(betas, self.shapedirs, "... k, v c k -> ... v c")
            + einsum(pose_feature, self.posedirs, "... k, k v c -> ... v c")
        )

        # Expression blend shapes (optional)
        if expression is not None:
            v_posed = v_posed + einsum(
                expression, self.expr_dirs, "... k, v c k -> ... v c"
            )

        del pose_feature, rot_mats

        # --- 4. Skinning ---
        T = einsum(self.lbs_weights, A, "v j, ... j c d -> ... v c d")
        verts = (
            einsum(T[..., :3, :3], v_posed, "... v c d, ... v d -> ... v c")
            + T[..., :3, 3]
        )

        # --- 5. Translation ---
        if transl is not None:
            verts = verts + transl[..., None, :]
            posed_joints = posed_joints + transl[..., None, :]

        return verts, posed_joints

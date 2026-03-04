from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from src.utils.keypoints import kps_to_bbx, multicam_3d_to_2d
from src.utils.smplx_lite import SmplxLiteV437Coco17


class H36MDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: Literal["train", "val", "test"],
        max_len: int = 100,
    ):
        self.root = Path(root)
        self.split = split

        self.data_dir = self.root / "processed"
        self.imgfeat_dir = self.root / "imgfeat"

        if self.split == "train":
            self.subjects = ["S1", "S5", "S6", "S7", "S8"]
        else:  # Both val and test will use S9, S11 for now
            self.subjects = ["S9", "S11"]

        self.sequences = []
        for subject in self.subjects:
            subject_dir = self.data_dir / subject
            if subject_dir.exists():
                for seq_file in subject_dir.glob("*.npz"):
                    self.sequences.append(f"{subject}/{seq_file.stem}")

        # Ensure consistent ordering
        self.sequences = sorted(self.sequences)

        self.max_len = max_len
        self.bm = SmplxLiteV437Coco17()

        self.N_CAMERAS = 4
        self.P = 1  # Human3.6M currently features only 1 person per sequence
        self.resolution = 1000

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence_name = self.sequences[idx]
        subject, seq = sequence_name.split("/")

        # Load npz annotations
        data = np.load(self.data_dir / f"{sequence_name}.npz", allow_pickle=True)

        # Load cached extracted features
        imgfeat = torch.load(
            self.imgfeat_dir / f"{sequence_name}.pt",
            map_location="cpu",
            weights_only=False,
        ).detach()  # Shape (P, L, C, 1024)

        P, L, C = imgfeat.shape[:3]
        if C != self.N_CAMERAS:
            raise ValueError(
                f"Expected {self.N_CAMERAS} cameras, got {C} for sequence {sequence_name}"
            )

        length = min(L, self.max_len)
        imgfeat = imgfeat[:, :length]

        # Process Camera Parameters
        # cam_f: (4, 2), cam_c: (4, 2)
        cam_f = torch.from_numpy(data["cam_f"]).float()
        cam_c = torch.from_numpy(data["cam_c"]).float()

        intrinsics = torch.zeros(C, 3, 3, dtype=torch.float32)
        intrinsics[:, 0, 0] = cam_f[:, 0]
        intrinsics[:, 1, 1] = cam_f[:, 1]
        intrinsics[:, 0, 2] = cam_c[:, 0]
        intrinsics[:, 1, 2] = cam_c[:, 1]
        intrinsics[:, 2, 2] = 1.0

        # cam_R: (4, 3, 3), cam_t: (4, 3) in mm -> meters
        cam_R = torch.from_numpy(data["cam_R"]).float()
        cam_t = torch.from_numpy(data["cam_t"]).float() / 1000.0

        extrinsics = torch.zeros(C, 3, 4, dtype=torch.float32)
        extrinsics[:, :3, :3] = cam_R
        extrinsics[:, :3, 3] = cam_t

        # Process SMPL parameters in world coordinates
        # root_pose: (L, 3), body_pose: (L, 63), shape: (L, 10), trans: (L, 3) in mm -> meters
        smpl_params_w = {
            "global_orient": torch.from_numpy(data["root_pose"][:length])
            .float()
            .unsqueeze(0),  # (1, L, 3)
            "body_pose": torch.from_numpy(data["body_pose"][:length])
            .float()
            .unsqueeze(0),  # (1, L, 63)
            "betas": torch.from_numpy(data["shape"][:length])
            .float()
            .unsqueeze(0),  # (1, L, 10)
            "transl": (
                torch.from_numpy(data["trans"][:length]).float() / 1000.0
            ).unsqueeze(0),  # (1, L, 3)
        }

        mhr_params = {}  # Empty dict for H36M

        # Compute forward pass to get 3D joints in world coordinates
        verts_3d_w, joints_3d_w = self.bm(**smpl_params_w)  # (P, L, 17, 3)

        # Transform world joints to each camera frame: (P, L, C, 17, 3)
        R = extrinsics[:, :3, :3]  # (C, 3, 3)
        t = extrinsics[:, :3, 3]  # (C, 3)

        joints_3d_c = (
            torch.einsum(
                "cij,plnj->plcni",
                R,
                joints_3d_w,
            )
            + t[None, None, :, None, :]
        )  # (P, L, C, 17, 3)

        # 2D projection
        joints_2d = multicam_3d_to_2d(joints_3d_c, intrinsics)  # (P, L, C, 17, 2)

        # Produce bounding boxes
        bbx_xys, bbx_xyxy = kps_to_bbx(
            joints_2d, (self.resolution, self.resolution), enlargement_factor=1.2
        )

        mask = torch.ones((P, length, C), dtype=torch.bool)

        # Pad short sequences to max_len
        T = self.max_len
        if length < T:
            pad_l = T - length

            def pad(t, dim=1):
                last = t.select(dim, -1)  # If dim=1, equivalent to t[:, -1, ...]
                last_expanded = last.unsqueeze(dim)

                # Repeat it `pad_l` times
                repeat_shape = [1] * t.ndim
                repeat_shape[dim] = pad_l
                padding = last_expanded.repeat(repeat_shape)

                return torch.cat([t, padding], dim=dim)

            imgfeat = pad(imgfeat)
            joints_3d_c = pad(joints_3d_c)
            joints_2d = pad(joints_2d)
            bbx_xys = pad(bbx_xys)
            bbx_xyxy = pad(bbx_xyxy)
            for k in smpl_params_w:
                smpl_params_w[k] = pad(smpl_params_w[k])
            mask = torch.cat(
                [mask, torch.zeros((P, pad_l, C), dtype=torch.bool)], dim=1
            )
            length = T

        # Expand dimensions to match (P, L, C, ...)
        intrinsics_exp = intrinsics.reshape(1, 1, C, 3, 3).expand(P, length, -1, -1, -1)
        extrinsics_exp = extrinsics.reshape(1, 1, C, 3, 4).expand(P, length, -1, -1, -1)

        img_size = (
            torch.tensor([self.resolution, self.resolution], dtype=torch.float32)
            .reshape(1, 1, 1, 2)
            .expand(P, length, C, -1)
        )

        video_paths = [
            Path(root_path) for root_path in data["video_paths"]
        ]  # Absolute / relative pointers mapping

        node_data = Data(
            num_nodes=P,
            sequence_name=sequence_name,
            video_paths=video_paths,
            imgfeat=imgfeat,
            joints_3d_c=joints_3d_c,
            smpl_params_w=smpl_params_w,
            mhr_params=mhr_params,
            intrinsics=intrinsics_exp,
            extrinsics=extrinsics_exp,
            joints_2d=joints_2d,
            bbx_xys=bbx_xys,
            bbx_xyxy=bbx_xyxy,
            mask=mask,
            img_size=img_size,
        )

        for key, item in node_data:
            if isinstance(item, torch.Tensor):
                node_data[key] = item.detach()
            elif isinstance(item, dict):
                for k in item:
                    if isinstance(item[k], torch.Tensor):
                        item[k] = item[k].detach()

        return node_data

    def get_sequence(self, sequence_name: str):
        if sequence_name not in self.sequences:
            raise ValueError(f"Sequence {sequence_name} not found in the dataset.")
        idx = self.sequences.index(sequence_name)
        return self[idx]

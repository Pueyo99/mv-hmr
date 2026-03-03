from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from src.utils.keypoints import kps_to_bbx, multicam_3d_to_2d
from src.utils.smplx_lite import SmplxLiteV437Coco17


# CALCULA Path = /mnt/gpid08/users/jorge.pueyo/harmony4d/
# ? <= len <= ?
class Harmony4DDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: Literal["train", "val"],
        max_len: int = 100,
        subsample_cameras: int = 0,
    ):
        self.root = Path(root)
        self.split = split if split == "train" else "test"

        self.data_dir = self.root / "preprocessed_files" / self.split
        self.img_dir = self.root / "undistorted_images" / self.split
        self.imgfeat_dir = self.root / "imgfeat" / self.split

        # 03_grappling2/015_grappling2 and 13_mma2/026_mma2 missing smplx_params
        # 01_hugging/001_hugging has 22 cameras instead of 20
        EXCLUDE = {
            "03_grappling2/015_grappling2",
            "13_mma2/026_mma2",
            "01_hugging/001_hugging",
        }
        self.sequences = [
            f"{s.parent.name}/{s.stem}"
            for s in self.data_dir.rglob("*.pt")
            if f"{s.parent.name}/{s.stem}" not in EXCLUDE
        ]

        self.max_len = max_len
        self.subsample_cameras = subsample_cameras
        self.bm = SmplxLiteV437Coco17()

        self.N_CAMERAS = 20

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence_name = self.sequences[idx]
        data = torch.load(
            self.data_dir / f"{sequence_name}.pt",
            map_location="cpu",
            weights_only=False,
        )
        imgfeat = torch.load(
            self.imgfeat_dir / f"{sequence_name}.pt",
            map_location="cpu",
            weights_only=False,
        ).detach()

        C = data["intrinsics"].shape[0]  # 20 cameras
        if C != self.N_CAMERAS:
            raise ValueError(
                f"Expected {self.N_CAMERAS} cameras, got {C} for sequence {sequence_name}"
            )
        intrinsics = data["intrinsics"]  # (C, 3, 3)
        extrinsics = data["extrinsics"]  # (C, 3, 4)

        if self.subsample_cameras > 0 and self.subsample_cameras < C:
            step = C // self.subsample_cameras
            cam_idx = torch.arange(0, C, step)[: self.subsample_cameras]
            intrinsics = intrinsics[cam_idx]
            extrinsics = extrinsics[cam_idx]
            imgfeat = imgfeat[:, :, cam_idx]
            C = self.subsample_cameras
            cam_numbers = [i.item() + 1 for i in cam_idx]
        else:
            cam_numbers = list(range(1, C + 1))

        # --- SMPLX world params ---
        smplx_raw = data["smplx_params"]
        P, L = smplx_raw["betas"].shape[:2]

        # Limit sequence length
        length = L if L <= self.max_len else self.max_len

        imgfeat = imgfeat[:, :length]

        # Flatten body_pose from (P, L, 21, 3) -> (P, L, 63) to match SmplxLite
        smpl_params_w = {
            "body_pose": smplx_raw["body_pose"][:, :length].reshape(P, length, -1),
            "global_orient": smplx_raw["global_orient"][:, :length, 0],
        }

        # Load all other available SMPL-X parameters
        for k, v in smplx_raw.items():
            if k not in ["body_pose", "global_orient"]:
                smpl_params_w[k] = v[:, :length]

        # --- MHR params ---
        # Harmony4D stores mhr_params as a list of dicts (one per person).
        # Stack into (P, L, D) tensors to match CHI3D format.
        mhr_raw = data["mhr_params"]
        mhr_params = {}
        for k in mhr_raw[0].keys():
            mhr_params[k] = torch.stack([mhr_raw[p][k] for p in range(P)])[:, :length]

        # --- Compute joints_3d in camera frame ---
        # Get world-frame 3D joints via SMPLX forward pass
        bm_kwargs = {
            k: smpl_params_w[k]
            for k in ["body_pose", "global_orient", "transl", "betas"]
        }
        verts_3d_w, joints_3d_w = self.bm(**bm_kwargs)  # (P, L, 17, 3)

        # Transform world joints to each camera frame: (P, L, C, 17, 3)
        R = extrinsics[:, :3, :3]  # (C, 3, 3)
        t = extrinsics[:, :3, 3]  # (C, 3)

        # joints_3d_w: (P, L, 17, 3) -> (P, L, 1, 17, 3)
        # R: (C, 3, 3) -> (1, 1, C, 3, 3)
        joints_3d_c = (
            torch.einsum(
                "cij,plnj->plcni",
                R,
                joints_3d_w,
            )
            + t[None, None, :, None, :]
        )  # (P, L, C, 17, 3)

        # --- 2D projection ---
        joints_2d = multicam_3d_to_2d(joints_3d_c, intrinsics)  # (P, L, C, 17, 2)

        # Use Harmony4D image dimensions
        img_height, img_width = 2160, 3840

        bbx_xys, bbx_xyxy = kps_to_bbx(
            joints_2d, (img_height, img_width), enlargement_factor=1.2
        )

        mask = torch.ones((P, length, C), dtype=torch.bool)

        # --- Pad short sequences to max_len for uniform batching ---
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
            for k in mhr_params:
                mhr_params[k] = pad(mhr_params[k])
            mask = torch.cat(
                [mask, torch.zeros((P, pad_l, C), dtype=torch.bool)], dim=1
            )
            length = T

        # Expand dimensions to match (P, L, C, ...)
        intrinsics_exp = intrinsics.reshape(1, 1, C, 3, 3).expand(P, length, -1, -1, -1)
        extrinsics_exp = extrinsics.reshape(1, 1, C, 3, 4).expand(P, length, -1, -1, -1)

        img_size = (
            torch.tensor([img_width, img_height], dtype=torch.float32)
            .reshape(1, 1, 1, 2)
            .expand(P, length, C, -1)
        )

        img_dirs = [
            self.img_dir / sequence_name / "exo" / f"cam{i:02d}" for i in cam_numbers
        ]

        data = Data(
            num_nodes=P,
            sequence_name=sequence_name,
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
            img_dirs=img_dirs,
        )

        for key, item in data:
            if isinstance(item, torch.Tensor):
                data[key] = item.detach()
            elif isinstance(item, dict):
                for k in item:
                    if isinstance(item[k], torch.Tensor):
                        item[k] = item[k].detach()

        return data

    def get_sequence(self, sequence_name: str):
        if sequence_name not in self.sequences:
            raise ValueError(f"Sequence {sequence_name} not found in the dataset.")
        idx = self.sequences.index(sequence_name)
        return self[idx]

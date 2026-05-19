from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from src.utils.keypoints import kps_to_bbx, multicam_3d_to_2d
from src.utils.smplx_lite import SmplxLiteV437Coco17


class Harmony4DDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: Literal["train", "val"],
        chunk_size: int = 100,
        stride: int = 50,
        subsample_cameras: int = 0,
        chunking: bool = True,
        use_detections: bool = False,
    ):
        self.root = Path(root)
        self.split = split if split == "train" else "test"

        self.data_dir = self.root / "preprocessed_files" / self.split
        self.img_dir = self.root / "undistorted_images" / self.split
        self.imgfeat_dir = self.root / "imgfeat" / self.split

        # 03_grappling2/015_grappling2 and 13_mma2/026_mma2 missing smplx_params
        # 01_hugging/001_hugging, 01_hugging/002_hugging has 22 cameras instead of 20
        EXCLUDE = {
            "03_grappling2/015_grappling2",
            "13_mma2/026_mma2",
            "01_hugging/001_hugging",
            "01_hugging/002_hugging",
        }
        sequences = [
            f"{s.parent.name}/{s.stem}"
            for s in self.data_dir.rglob("*.pt")
            if f"{s.parent.name}/{s.stem}" not in EXCLUDE
        ]

        self.chunk_size = chunk_size
        self.stride = stride
        self.subsample_cameras = subsample_cameras
        self.chunking = chunking
        self.use_detections = use_detections

        self.bm = SmplxLiteV437Coco17()
        self.N_CAMERAS = 20

        # Build chunk index: list of (seq_name, frame_start)
        import json

        cache_path = self.root / f"seq_lengths_{self.split}.json"

        if not cache_path.exists():
            raise FileNotFoundError(
                f"Missing seq_lengths cache at {cache_path}. Run cache script first."
            )

        with open(cache_path, "r") as f:
            seq_lengths = json.load(f)

        self.sequences = []
        for seq in sorted(sequences):
            if seq in seq_lengths:
                self.sequences.append(seq)

        self.chunks = []
        for seq in self.sequences:
            L = seq_lengths[seq]
            if self.chunking:
                for start in range(0, max(1, L - chunk_size + 1), stride):
                    self.chunks.append((seq, start))
            else:
                self.chunks.append((seq, 0))

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        sequence_name, start = self.chunks[idx]
        if self.chunking:
            end = start + self.chunk_size
        else:
            end = None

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
        P, L_full = smplx_raw["betas"].shape[:2]

        if end is None:
            end = L_full

        # Clamp chunk window to actual sequence length
        actual_end = min(end, L_full)
        length = actual_end - start

        imgfeat = imgfeat[:, start:actual_end]

        # Flatten body_pose from (P, L, 21, 3) -> (P, L, 63) to match SmplxLite
        smpl_params_w = {
            "body_pose": smplx_raw["body_pose"][:, start:actual_end].reshape(
                P, length, -1
            ),
            "global_orient": smplx_raw["global_orient"][:, start:actual_end, 0],
        }

        # Load all other available SMPL-X parameters
        for k, v in smplx_raw.items():
            if k not in ["body_pose", "global_orient"]:
                smpl_params_w[k] = v[:, start:actual_end]


        # --- Compute joints_3d in camera frame ---
        # Get world-frame 3D joints via SMPLX forward pass
        bm_kwargs = {
            k: smpl_params_w[k]
            for k in ["body_pose", "global_orient", "transl", "betas"]
        }
        _, joints_3d_w = self.bm(**bm_kwargs)  # (P, L, 17, 3)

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

        detections_2d = torch.load(self.root / "detected_joints" / f"{sequence_name}.pt", weights_only=True)[:, start:actual_end]
        if self.use_detections:
            joints_2d = detections_2d[..., :2]
            confidence_scores = detections_2d[..., 2]
        else:
            joints_2d = multicam_3d_to_2d(joints_3d_c, intrinsics)  # (P, L, C, 17, 2)
            #confidence_scores = detections_2d[..., 2]
            confidence_scores = torch.ones_like(joints_2d[..., 0])


        # Use Harmony4D image dimensions
        img_height, img_width = 2160, 3840

        bbx_xys, bbx_xyxy = kps_to_bbx(
            joints_2d, (img_height, img_width), enlargement_factor=1.2
        )

        mask = torch.ones((P, length, C), dtype=torch.bool)

        # Pad last chunk to chunk_size if sequence ended early
        if self.chunking:
            T = self.chunk_size
        else:
            T = length

        if length < T:
            pad_l = T - length

            def pad(t, dim=1):
                last = t.select(dim, -1).unsqueeze(dim)
                repeat_shape = [1] * t.ndim
                repeat_shape[dim] = pad_l
                return torch.cat([t, last.repeat(repeat_shape)], dim=dim)

            imgfeat = pad(imgfeat)
            joints_3d_c = pad(joints_3d_c)
            joints_2d = pad(joints_2d)
            confidence_scores = pad(confidence_scores)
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
            torch.tensor([img_width, img_height], dtype=torch.float32)
            .reshape(1, 1, 1, 2)
            .expand(P, length, C, -1)
        )

        img_dirs = [self.img_dir / sequence_name / f"cam{i:02d}" for i in cam_numbers]

        data = Data(
            num_nodes=P,
            sequence_name=sequence_name,
            imgfeat=imgfeat,
            joints_3d_c=joints_3d_c,
            smpl_params_w=smpl_params_w,
            intrinsics=intrinsics_exp,
            extrinsics=extrinsics_exp,
            joints_2d=joints_2d,
            confidence_scores=confidence_scores,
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

        if not self.chunking:
            idx = self.sequences.index(sequence_name)
            return self[idx]
        else:
            raise ValueError(
                "get_sequence requires initializing the dataset with chunking=False"
            )

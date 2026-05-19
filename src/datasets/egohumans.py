import json
from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from src.utils.keypoints import kps_to_bbx, multicam_3d_to_2d
from src.utils.smplx_lite import SmplxLiteV437Coco17


class EgoHumansDataset(Dataset):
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
        self.data_dir = self.root / "preprocessed_files"
        self.img_dir = self.root / "undistorted_images"
        self.imgfeat_dir = self.root / "imgfeat"

        self.chunk_size = chunk_size
        self.stride = stride
        self.subsample_cameras = subsample_cameras
        self.chunking = chunking
        self.use_detections = use_detections

        cache_path = self.root / "seq_lengths_egohumans.json"
        if not cache_path.exists():
            raise FileNotFoundError(
                f"Missing seq-lengths cache at {cache_path}. "
                "Run: python processing_code/build_seq_lengths_egohumans.py"
            )
        with open(cache_path) as f:
            seq_lengths = json.load(f)

        sequences = sorted(
            f"{s.parent.name}/{s.stem}"
            for s in self.data_dir.rglob("*.pt")
        )

        # Filter wrongly processed sequences
        sequences = [seq for seq in sequences if seq in seq_lengths]

        if split == "val":
            self.sequences = [seq for seq in sequences if seq.split("/")[0] in ["01_tagging", "02_lego", "03_fencing"]]
        else:
            self.sequences = [seq for seq in sequences if seq.split("/")[0] not in ["01_tagging", "02_lego", "03_fencing"]]

        self.bm = SmplxLiteV437Coco17()


        self.chunks = []
        for seq in self.sequences:
            L = seq_lengths[seq]
            if self.chunking:
                for start in range(0, max(1, L - chunk_size + 1), stride):
                    if L - start < 20:
                        continue
                    self.chunks.append((seq, start))
            else:
                self.chunks.append((seq, 0))

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        sequence_name, start = self.chunks[idx]
        end = start + self.chunk_size if self.chunking else None

        data = torch.load(
            self.data_dir / f"{sequence_name}.pt",
            map_location="cpu",
            weights_only=False,
        )
        imgfeat = torch.load(
            self.imgfeat_dir / f"{sequence_name}.pt",
            map_location="cpu",
            weights_only=False,
        ).detach()  # (P, L, C, 1024)

        intrinsics = data["intrinsics"]  # (C, 3, 3)
        extrinsics = data["extrinsics"]  # (C, 3, 4)
        C = intrinsics.shape[0]

        if self.subsample_cameras > 0 and self.subsample_cameras < C:
            step = C // self.subsample_cameras
            cam_idx = torch.arange(0, C, step)[: self.subsample_cameras].tolist()
            intrinsics = intrinsics[cam_idx]
            extrinsics = extrinsics[cam_idx]
            imgfeat = imgfeat[:, :, cam_idx]
            C = self.subsample_cameras
        else:
            cam_idx = None

        # World-frame joints: (P, L, 17, 3) — drop the confidence dimension
        joints_3d_w = data["joints3d"][:, :, :, :3].float()


        P, L_full = data["smplx_params"]["body_pose"].shape[:2]

        if end is None:
            end = L_full
        actual_end = min(end, L_full)
        length = actual_end - start

        imgfeat = imgfeat[:, start:actual_end]
        #joints_3d_w = joints_3d_w[:, start:actual_end]

        if length < 10:
             print(start, end, actual_end, L_full)
             raise ValueError(f"Chunk from {start} to {end} in sequence {sequence_name} is too short (length {length}). Consider reducing chunk_size or stride.")

        smpl_params_w = {k: v[:, start:actual_end].reshape(P, length, -1) for k, v in data["smplx_params"].items()}

        bm_kwargs = {
            k: smpl_params_w[k]
            for k in ["body_pose", "global_orient", "transl", "betas"]
        }
        verts_3d_w, joints_3d_w = self.bm(**bm_kwargs)  # (P, L, 17, 3)

        # Transform world joints to each camera frame: (P, L, C, 17, 3)
        R = extrinsics[:, :3, :3]  # (C, 3, 3)
        t = extrinsics[:, :3, 3]   # (C, 3)
        joints_3d_c = (
            torch.einsum("cij,plnj->plcni", R, joints_3d_w)
            + t[None, None, :, None, :]
        )

        if self.use_detections:
            detections_2d = torch.load(self.root / "detected_joints" / f"{sequence_name}.pt", weights_only=True)[:, start:actual_end]
            joints_2d = detections_2d[..., :2]
            confidence_scores = detections_2d[..., 2]

        else:
            joints_2d = multicam_3d_to_2d(joints_3d_c, intrinsics)  # (P, L, C, 17, 2)
            confidence_scores = torch.ones_like(joints_2d[..., 0])

        img_height, img_width = 2160, 3840
        bbx_xys, bbx_xyxy = kps_to_bbx(
            joints_2d, (img_height, img_width), enlargement_factor=1.2
        )

        mask = torch.ones((P, length, C), dtype=torch.bool)

        T = self.chunk_size if self.chunking else length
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

        intrinsics_exp = intrinsics.reshape(1, 1, C, 3, 3).expand(P, length, -1, -1, -1)
        extrinsics_exp = extrinsics.reshape(1, 1, C, 3, 4).expand(P, length, -1, -1, -1)

        img_size = (
            torch.tensor([img_width, img_height], dtype=torch.float32)
            .reshape(1, 1, 1, 2)
            .expand(P, length, C, -1)
        )


        img_dirs = [self.img_dir / sequence_name / f"cam{i+1:02d}" for i in cam_idx]

        result = Data(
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

        for key, item in result:
            if isinstance(item, torch.Tensor):
                result[key] = item.detach()
            elif isinstance(item, dict):
                for k in item:
                    if isinstance(item[k], torch.Tensor):
                        item[k] = item[k].detach()

        return result

    def get_sequence(self, sequence_name: str):
        if sequence_name not in self.sequences:
            raise ValueError(f"Sequence {sequence_name} not found in the dataset.")
        if not self.chunking:
            idx = self.sequences.index(sequence_name)
            return self[idx]
        raise ValueError(
            "get_sequence requires initializing the dataset with chunking=False"
        )

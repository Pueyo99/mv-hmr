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
        chunk_size: int = 100,
        stride: int = 50,
        chunking: bool = True,
        use_detections: bool = False,
    ):
        self.root = Path(root)
        self.split = split

        self.data_dir = self.root / "processed"
        self.imgfeat_dir = self.root / "imgfeat"

        if self.split == "train":
            self.subjects = ["S1", "S5", "S6", "S7", "S8"]
        else:  # Both val and test will use S9, S11 for now
            self.subjects = ["S9", "S11"]

        self.chunk_size = chunk_size
        self.stride = stride
        self.chunking = chunking
        self.use_detections = use_detections

        self.bm = SmplxLiteV437Coco17()
        self.N_CAMERAS = 4
        self.P = 1  # Human3.6M currently features only 1 person per sequence
        self.resolution = 1000

        # Build chunk index: list of (seq_name, frame_start)
        import json

        cache_path = self.root / "seq_lengths.json"

        if not cache_path.exists():
            raise FileNotFoundError(
                f"Missing seq_lengths cache at {cache_path}. Run cache script first."
            )

        with open(cache_path, "r") as f:
            seq_lengths = json.load(f)

        self.sequences = []
        excluded_sequences = {
            "S9/Greeting_sub2",
            "S9/Phoning_sub2",
            "S9/SittingDown_sub2",
            "S9/Waiting_sub1",
            "S9/Walking_sub2",
        }
        
        for subject in self.subjects:
            subject_dir = self.imgfeat_dir / subject
            if not subject_dir.exists():
                continue
            for feat_file in sorted(subject_dir.glob("*.pt")):
                seq = f"{subject}/{feat_file.stem}"
                if seq in excluded_sequences:
                    continue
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
        subject, seq = sequence_name.split("/")

        # Load npz annotations
        data = np.load(self.data_dir / f"{sequence_name}.npz", allow_pickle=True)

        # Load cached extracted features
        imgfeat = torch.load(
            self.imgfeat_dir / f"{sequence_name}.pt",
            map_location="cpu",
            weights_only=False,
        ).detach()  # Shape (P, L_full, C, 1024)

        P, L_full, C = imgfeat.shape[:3]
        if C != self.N_CAMERAS:
            raise ValueError(
                f"Expected {self.N_CAMERAS} cameras, got {C} for sequence {sequence_name}"
            )

        if self.chunking:
            end = start + self.chunk_size
        else:
            end = L_full

        actual_end = min(end, L_full)
        length = actual_end - start
        imgfeat = imgfeat[:, start:actual_end]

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
            "global_orient": torch.from_numpy(data["root_pose"][start:actual_end]).float().unsqueeze(0),  # (1, L, 3)
            "body_pose": torch.from_numpy(data["body_pose"][start:actual_end]).float().unsqueeze(0),  # (1, L, 63)
            "betas": torch.from_numpy(data["shape"][start:actual_end]).float().unsqueeze(0),  # (1, L, 10)
            "transl": torch.from_numpy(data["trans"][start:actual_end]).float().unsqueeze(0),  # (1, L, 3)
        }

        # Compute forward pass to get 3D joints in world coordinates
        _, joints_3d_w = self.bm(**smpl_params_w)  # (P, L, 17, 3)

        smpl_params_w.update(
            {
                "expression": torch.zeros((1, length, 10), dtype=torch.float32),
                "jaw_pose": torch.zeros((1, length, 1, 3), dtype=torch.float32),
                "leye_pose": torch.zeros((1, length, 1, 3), dtype=torch.float32),
                "reye_pose": torch.zeros((1, length, 1, 3), dtype=torch.float32),
                "left_hand_pose": torch.zeros((1, length, 15, 3), dtype=torch.float32),
                "right_hand_pose": torch.zeros((1, length, 15, 3), dtype=torch.float32),
            }
        )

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

        detections_2d = torch.load(self.root / "detected_joints" / f"{sequence_name}.pt", weights_only=True)[:, start:actual_end]
        if self.use_detections:
            joints_2d = detections_2d[..., :2]
            confidence_scores = detections_2d[..., 2]
        else:
            joints_2d = multicam_3d_to_2d(joints_3d_c, intrinsics)  # (P, L, C, 17, 2)
            #confidence_scores = detections_2d[..., 2]
            confidence_scores = torch.ones_like(joints_2d[..., 0])

        # Produce bounding boxes
        bbx_xys, bbx_xyxy = kps_to_bbx(
            joints_2d, (self.resolution, self.resolution), enlargement_factor=1.2
        )

        mask = torch.ones((P, length, C), dtype=torch.bool)

        # Pad last chunk to chunk_size if sequence ended early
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
            bbx_xys = pad(bbx_xys)
            bbx_xyxy = pad(bbx_xyxy)
            for k in smpl_params_w:
                smpl_params_w[k] = pad(smpl_params_w[k])
                
            # mask gets 0 padding explicitly since it signifies missing frames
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
            self.root / video_path for video_path in data["video_paths"]
        ]  # Absolute / relative pointers mapping

        node_data = Data(
            num_nodes=P,
            sequence_name=sequence_name,
            video_paths=video_paths,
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

        if not self.chunking:
            idx = self.sequences.index(sequence_name)
            return self[idx]
        else:
            raise ValueError(
                "get_sequence requires initializing the dataset with chunking=False"
            )

from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from src.utils.keypoints import kps_to_bbx, multicam_3d_to_2d

# from src.utils.render import MeshRenderer
from src.utils.smplx_lite import SmplxLiteV437Coco17


# CALCULA Path = /mnt/gpid08/users/jorge.pueyo/chi3d/
# 105 <= len <= 345
class CHI3Dataset(Dataset):
    def __init__(
        self,
        root: str,
        split: Literal["train"] = "train",
        chunk_size: int = 100,
        stride: int = 50,
        chunking: bool = True,
        use_detections: bool = False,
    ):
        self.root = Path(root)
        self.split = split
        self.chunking = chunking
        self.use_detections = use_detections

        if self.split != "train":
            raise ValueError(
                "CHI3Dataset is strictly meant for training. Use split='train'."
            )

        self.data_dir = self.root / "preprocessed_gt"
        self.video_dir = self.root / "train"
        self.imgfeat_dir = self.root / "imgfeat"

        self.cameras = ["50591643", "58860488", "60457274", "65906101"]
        self.chunk_size = chunk_size
        self.stride = stride
        self.bm = SmplxLiteV437Coco17()

        # Build chunk index: list of (seq_name, frame_start)
        import json

        cache_path = self.root / "seq_lengths.json"

        if not cache_path.exists():
            raise FileNotFoundError(
                f"Missing seq_lengths cache at {cache_path}. Run cache script first."
            )

        with open(cache_path, "r") as f:
            seq_lengths = json.load(f)

        sequences = sorted(s.stem for s in self.data_dir.glob("*.pt"))
        self.chunks = []
        for seq in sequences:
            if seq not in seq_lengths:
                continue
            L = seq_lengths[seq]
            for start in range(0, max(1, L - chunk_size + 1), stride):
                self.chunks.append((seq, start))

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        sequence_name, start = self.chunks[idx]
        end = start + self.chunk_size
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

        P, L, C = imgfeat.shape[:3]

        # Slice the chunk window
        actual_end = min(end, L)
        length = actual_end - start
        imgfeat = imgfeat[:, start:actual_end]

        intrinsics = data["intrinsics"]
        extrinsics = data["extrinsics"]

        # Load MHR Parameters
        mhr_params = data["mhr_params"]
        for k, v in mhr_params.items():
            mhr_params[k] = v[:, start:actual_end]

        # Load SMPLX Parameters
        smpl_params_w = {k: v[:, start:actual_end] for k, v in data["smplx_w"].items()}
        smpl_params_c = {k: v[:, start:actual_end] for k, v in data["smplx_c"].items()}

        # Repeat body_pose and betas for each camera -> (P, L, C, D)
        smpl_params_c["body_pose"] = (
            smpl_params_w["body_pose"].unsqueeze(2).repeat(1, 1, C, 1)
        )
        smpl_params_c["betas"] = smpl_params_w["betas"].unsqueeze(2).repeat(1, 1, C, 1)

        bm_kwargs = {
            k: smpl_params_c[k]
            for k in ["body_pose", "global_orient", "transl", "betas"]
        }
        verts_3d_c, joints_3d_c = self.bm(**bm_kwargs)

        joints_2d = multicam_3d_to_2d(joints_3d_c, intrinsics)
        confidence_scores = torch.ones_like(joints_2d[..., 0])

        # Use standard CHI3D image dimensions (avoids blocking video I/O in multi-GPU training)
        img_height, img_width = 900, 900

        # Store video paths for potential future use (without reading frames)
        subject, action = sequence_name.split("_")
        video_paths = [
            self.video_dir / subject / "videos" / camera_name / f"{action}.mp4"
            for camera_name in self.cameras
        ]

        bbx_xys, bbx_xyxy = kps_to_bbx(
            joints_2d, (img_height, img_width), enlargement_factor=1.2
        )

        mask = torch.ones((P, length, C), dtype=torch.bool)

        # Pad last chunk to chunk_size if sequence ended early
        T = self.chunk_size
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
            for k in smpl_params_c:
                smpl_params_c[k] = pad(smpl_params_c[k])
            for k in mhr_params:
                mhr_params[k] = pad(mhr_params[k])
            verts_3d_c = pad(verts_3d_c)
            mask = torch.cat(
                [mask, torch.zeros((P, pad_l, C), dtype=torch.bool)], dim=1
            )
            length = T

        # Expand static camera tensors to (P, L, C, ...)
        intrinsics = intrinsics.reshape(1, 1, C, 3, 3).expand(P, length, -1, -1, -1)
        extrinsics = extrinsics.reshape(1, 1, C, 3, 4).expand(P, length, -1, -1, -1)

        img_size = (
            torch.tensor([img_width, img_height], dtype=torch.float32)
            .reshape(1, 1, 1, 2)
            .expand(P, length, C, -1)
        )

        data = Data(
            num_nodes=P,
            sequence_name=sequence_name,
            video_paths=video_paths,
            verts_3d_c=verts_3d_c,
            joints_3d_c=joints_3d_c,
            smpl_params_w=smpl_params_w,
            smpl_params_c=smpl_params_c,
            mhr_params=mhr_params,
            intrinsics=intrinsics,
            extrinsics=extrinsics,
            joints_2d=joints_2d,
            confidence_scores=confidence_scores,
            bbx_xys=bbx_xys,
            bbx_xyxy=bbx_xyxy,
            imgfeat=imgfeat,
            mask=mask,
            img_size=img_size,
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


"""
    def render_frame(self, sequence_name: str, frame_id: int, camera_id: int):
        # Get vertices for the specified frame and camera
        data = torch.load(self.data_dir / f"{sequence_name}.pt")
        intrinsics = data["intrinsics"][camera_id]
        C = data["intrinsics"].shape[0]

        smpl_params_c = data["smplx_c"]
        smpl_params_c["body_pose"] = (
            smpl_params_c["body_pose"].unsqueeze(2).repeat(1, 1, C, 1)
        )
        smpl_params_c["betas"] = smpl_params_c["betas"].unsqueeze(2).repeat(1, 1, C, 1)

        smplx_input = {k: v[:, frame_id, camera_id] for k, v in smpl_params_c.items()}
        verts, faces = MeshRenderer.get_verts_faces(smplx_input)

        # Obtain background frame
        subject, action = sequence_name.replace(".json", "").split("_")
        camera_name = self.cameras[camera_id]
        video_path = self.video_dir / subject / "videos" / camera_name / f"{action}.mp4"

        frame_generator = sv.get_video_frames_generator(video_path)
        for i, f in enumerate(frame_generator):
            if i == frame_id:
                break

        # Create renderer
        height, width, _ = f.shape
        device = "cuda" if torch.cuda.is_available() else "cpu"
        renderer = MeshRenderer(height, width, faces, device=device)

        P = smplx_input["body_pose"].shape[0]
        colors = PastelColors.as_tensor()[:P].to(device)

        # Render
        render_img = renderer.render(
            vertices=verts,
            camera_matrix=intrinsics,
            background=f,
            vertex_colors=colors,
        )

        return render_img, verts

    def render_sequence(
        self,
        sequence_name: str,
        smpl_params_c: dict = None,
        smpl_params_w: dict = None,
        save_dir: str = None,
    ) -> None | list:
        from einops import einsum
        from tqdm.auto import tqdm

        from src.utils.smplx_lite import smplx_c_to_verts, smplx_w_to_verts

        device = "cuda" if torch.cuda.is_available() else "cpu"
        assert device == "cuda", "Rendering on CPU is too slow, please use a GPU."

        data = torch.load(self.data_dir / f"{sequence_name}.pt")
        intrinsics = data["intrinsics"]
        C = data["intrinsics"].shape[0]

        if smpl_params_w is not None:
            smplx_input = {k: v.to(device) for k, v in smpl_params_w.items()}
            verts = smplx_w_to_verts(smplx_input)
            P, L = verts.shape[:2]

            extrinsics = (
                data["extrinsics"].expand(P, L, -1, -1, -1).to(device)
            )  # (P, L, C, 3, 4)

            R = extrinsics[..., :3, :3].to(device)  # (P, L, C, 3, 3)
            t = extrinsics[..., :3, 3].to(device)  # (P, L, C, 3, 1)
            verts = einsum(
                R, verts.unsqueeze(2), "... i j, ... v j -> ... v i"
            ) + t.unsqueeze(-2)

        elif smpl_params_c is None:
            smpl_params_c = data["smplx_c"]
            smpl_params_c["body_pose"] = (
                smpl_params_c["body_pose"].unsqueeze(2).repeat(1, 1, C, 1)
            )
            smpl_params_c["betas"] = (
                smpl_params_c["betas"].unsqueeze(2).repeat(1, 1, C, 1)
            )

            smplx_input = {k: v.to(device) for k, v in smpl_params_c.items()}

            verts = smplx_c_to_verts(smplx_input)

        faces = torch.load(
            "/home/usuaris/imatge/jorge.pueyo/mv-hmr/src/utils/files/smpl_faces.pt"
        )

        # Obtain background frames
        subject, action = sequence_name.replace(".json", "").split("_")
        video_paths = [
            self.video_dir / subject / "videos" / camera_name / f"{action}.mp4"
            for camera_name in self.cameras
        ]

        frame_generators = [
            sv.get_video_frames_generator(video_paths[cam_idx]) for cam_idx in range(C)
        ]

        rendered_cams = []
        out_path = Path(save_dir) / sequence_name
        out_path.mkdir(parents=True, exist_ok=True)

        for cam_idx in tqdm(range(C), desc="Rendering cameras"):
            # Create renderer
            frame_generator = frame_generators[cam_idx]
            first_frame = next(frame_generator)

            height, width, _ = first_frame.shape
            renderer = MeshRenderer(height, width, faces, device=device)

            P = smplx_input["body_pose"].shape[0]
            colors = PastelColors.as_tensor()[:P].to(device)

            # Render frames
            rendered_imgs = []
            rendered_imgs.append(
                renderer.render(
                    vertices=verts[:, 0, cam_idx],
                    camera_matrix=intrinsics[cam_idx],
                    background=first_frame,
                    vertex_colors=colors,
                )
            )
            for frame_idx, bg_frame in tqdm(
                enumerate(frame_generator),
                desc="Rendering frames",
                total=verts.shape[1],
            ):
                rendered_imgs.append(
                    renderer.render(
                        vertices=verts[:, frame_idx, cam_idx],
                        camera_matrix=intrinsics[cam_idx],
                        background=bg_frame,
                        vertex_colors=colors,
                    )
                )

            # Optionally convert list of frames to video
            if save_dir is not None:
                video_info = sv.VideoInfo.from_video_path(video_paths[cam_idx])

                with sv.VideoSink(
                    target_path=out_path / f"cam_{cam_idx}.mp4",
                    video_info=video_info,
                ) as sink:
                    for img in rendered_imgs:
                        sink.write_frame(img)
            else:
                rendered_cams.append(rendered_imgs)

        if save_dir is None:
            return rendered_cams
"""

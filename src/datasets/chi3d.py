from pathlib import Path
from typing import Literal

import supervision as sv
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from src.utils.colors import PastelColors
from src.utils.keypoints import kps_to_bbx, multicam_3d_to_2d
from src.utils.render import MeshRenderer
from src.utils.smplx_lite import SmplxLiteV437Coco17


# CALCULA Path = /mnt/gpid08/users/jorge.pueyo/chi3d/
# 105 <= len <= 345
class CHI3Dataset(Dataset):
    def __init__(
        self, root: str, split: Literal["train", "val", "test"], max_len: int = 100
    ):
        self.root = Path(root)
        self.data_dir = self.root / "preprocessed_gt"
        self.video_dir = self.root / "train"

        self.sequences = [s.stem for s in self.data_dir.glob("*.pt")]

        self.split = split
        if self.split == "train":
            self.sequences = self.sequences[:-100]
        else:
            self.sequences = self.sequences[-100:]

        self.cameras = ["50591643", "58860488", "60457274", "65906101"]

        self.max_len = max_len
        self.bm = SmplxLiteV437Coco17()

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence_name = self.sequences[idx]
        data = torch.load(self.data_dir / f"{sequence_name}.pt")

        imgfeat = torch.load(self.root / "imgfeat" / f"{sequence_name}.pt")
        P, L, C, _ = imgfeat.shape

        # Limit sequence length for train and val splits
        length = L if self.split == "test" else self.max_len

        imgfeat = imgfeat[:, :length]

        intrinsics = data["intrinsics"]
        extrinsics = data["extrinsics"]

        smpl_params_w = {k: v[:, :length] for k, v in data["smplx_w"].items()}
        smpl_params_c = {k: v[:, :length] for k, v in data["smplx_c"].items()}

        # Repeat body_pose and betas for each camera -> (P, L, C, D)
        smpl_params_c["body_pose"] = (
            smpl_params_c["body_pose"].unsqueeze(2).repeat(1, 1, C, 1)
        )
        smpl_params_c["betas"] = smpl_params_c["betas"].unsqueeze(2).repeat(1, 1, C, 1)

        verts_3d_c, joints_3d_c = self.bm(**smpl_params_c)

        joints_2d = multicam_3d_to_2d(joints_3d_c, intrinsics)

        # Obtain image dimensions
        subject, action = sequence_name.replace(".json", "").split("_")
        video_paths = [
            self.video_dir / subject / "videos" / camera_name / f"{action}.mp4"
            for camera_name in self.cameras
        ]
        frame_generator = sv.get_video_frames_generator(video_paths[0])
        frame = next(frame_generator)
        img_height, img_width = frame.shape[:2]
        assert img_height > 0 and img_width > 0, "Invalid image resolution."

        bbx_xys, bbx_xyxy = kps_to_bbx(
            joints_2d, (img_height, img_width), enlargement_factor=1.2
        )

        mask = torch.ones((P, length, C), dtype=torch.bool)

        # # Define a no movement camera angular velocity
        # cam_angvel = (
        #     torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32)
        #     .view(1, 1, 1, 6)
        #     .expand(P, L, C, -1)
        # )

        # Expand dimensions to match (P, L, C, ...)
        intrinsics = intrinsics.reshape(1, 1, C, 3, 3).expand(P, length, -1, -1, -1)
        R_c2gv = (
            extrinsics[..., :3, :3]
            .clone()
            .reshape(1, 1, C, 3, 3)
            .expand(P, length, -1, -1, -1)
        )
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
            intrinsics=intrinsics,
            extrinsics=extrinsics,
            joints_2d=joints_2d,
            bbx_xys=bbx_xys,
            bbx_xyxy=bbx_xyxy,
            imgfeat=imgfeat,
            mask=mask,
            R_c2gv=R_c2gv,
            img_size=img_size,
        )

        return data

    def get_sequence(self, sequence_name: str):
        if sequence_name not in self.sequences:
            raise ValueError(f"Sequence {sequence_name} not found in the dataset.")
        idx = self.sequences.index(sequence_name)
        return self[idx]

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
        self, sequence_name: str, smpl_params_c: dict = None, save_dir: str = None
    ) -> None | list:
        from tqdm.auto import tqdm

        from src.utils.smplx_lite import smplx_c_to_verts
        # Get vertices for the specified frame and camera

        data = torch.load(self.data_dir / f"{sequence_name}.pt")
        intrinsics = data["intrinsics"]
        C = data["intrinsics"].shape[0]

        if smpl_params_c is None:
            smpl_params_c = data["smplx_c"]
            smpl_params_c["body_pose"] = (
                smpl_params_c["body_pose"].unsqueeze(2).repeat(1, 1, C, 1)
            )
            smpl_params_c["betas"] = (
                smpl_params_c["betas"].unsqueeze(2).repeat(1, 1, C, 1)
            )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        assert device == "cuda", "Rendering on CPU is too slow, please use a GPU."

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
                enumerate(frame_generator), desc="Rendering frames"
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

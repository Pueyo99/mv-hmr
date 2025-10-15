from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import torch
from einops import rearrange
from tqdm.auto import tqdm

from src.imgfeat_extractor.hmr2 import HMR2, load_hmr2

IMAGE_MEAN = torch.tensor([0.485, 0.456, 0.406])
IMAGE_STD = torch.tensor([0.229, 0.224, 0.225])


def crop_and_resize(img, bbx_xy, bbx_s, dst_size=256, enlarge_ratio=1.2):
    """
    Args:
        img: (H, W, 3)
        bbx_xy: (2,)
        bbx_s: scalar
    """
    hs = bbx_s * enlarge_ratio / 2
    src = np.stack(
        [
            bbx_xy - hs,  # left-up corner
            bbx_xy + np.array([hs, -hs]),  # right-up corner
            bbx_xy,  # center
        ]
    ).astype(np.float32)
    dst = np.array(
        [[0, 0], [dst_size - 1, 0], [dst_size / 2 - 0.5, dst_size / 2 - 0.5]],
        dtype=np.float32,
    )
    A = cv2.getAffineTransform(src, dst)

    img_crop = cv2.warpAffine(img, A, (dst_size, dst_size), flags=cv2.INTER_LINEAR)
    bbx_xys_final = np.array([*bbx_xy, bbx_s * enlarge_ratio])
    return img_crop, bbx_xys_final


def get_batch(imgs, bbx_xys, img_ds=1.0, img_dst_size=256):
    gt_center = bbx_xys[:, :2]
    gt_bbx_size = bbx_xys[:, 2]

    # Blur image to avoid aliasing artifacts
    if True:
        gt_bbx_size_ds = gt_bbx_size * img_ds
        ds_factors = ((gt_bbx_size_ds * 1.0) / img_dst_size / 2.0).numpy()
        imgs = np.stack(
            [
                # gaussian(v, sigma=(d - 1) / 2, channel_axis=2, preserve_range=True) if d > 1.1 else v
                cv2.GaussianBlur(v, (5, 5), (d - 1) / 2) if d > 1.1 else v
                for v, d in zip(imgs, ds_factors)
            ]
        )

    # Output
    imgs_list = []
    bbx_xys_ds_list = []
    for i, _ in enumerate(imgs):
        img, bbx_xys_ds = crop_and_resize(
            imgs[i],
            gt_center[i] * img_ds,
            gt_bbx_size[i] * img_ds,
            img_dst_size,
            enlarge_ratio=1.2,
        )
        imgs_list.append(img)
        bbx_xys_ds_list.append(bbx_xys_ds)

    imgs = torch.from_numpy(np.stack(imgs_list))  # (F, 256, 256, 3), RGB
    bbx_xys = torch.from_numpy(np.stack(bbx_xys_ds_list)) / img_ds  # (F, 3)

    imgs = ((imgs / 255.0 - IMAGE_MEAN) / IMAGE_STD).permute(
        0, 3, 1, 2
    )  # (F, 3, 256, 256)
    return imgs, bbx_xys


class Extractor:
    def __init__(self, tqdm_leave=True):
        self.extractor: HMR2 = load_hmr2().cuda().eval()
        self.tqdm_leave = tqdm_leave

    def extract_video_features(self, images, bbx_xys, img_ds=0.5):
        """
        img_ds makes the image smaller, which is useful for faster processing
        """
        img_ds = 1.0
        imgs, bbx_xys = get_batch(images, bbx_xys, img_ds=img_ds)

        # Inference
        F, _, H, W = imgs.shape  # (F, 3, H, W)
        imgs = imgs.cuda()
        batch_size = 256  # 5GB GPU memory, occupies all CUDA cores of 3090
        features = []
        # for j in tqdm(range(0, F, batch_size), desc="HMR2 Feature", leave=self.tqdm_leave):
        for j in range(0, F, batch_size):
            imgs_batch = imgs[j : j + batch_size]

            with torch.no_grad():
                feature = self.extractor({"img": imgs_batch})
                features.append(feature.detach().cpu())

        features = torch.cat(features, dim=0).clone()  # (F, 1024)
        return features


def process_chi3d():
    from src.datasets import CHI3Dataset

    dataset = CHI3Dataset("/mnt/gpid08/users/jorge.pueyo/chi3d/")
    extractor = Extractor()
    out_dir = Path("/mnt/gpid08/users/jorge.pueyo/chi3d/imgfeat")

    for sequence in tqdm(dataset):
        P, L, C = sequence.bbx_xys.shape[:3]
        sequence_imgfeat = torch.empty((P, L, C, 1024), dtype=torch.float32)

        for camera_idx, video_path in enumerate(sequence.video_paths):
            bbx_xys = sequence.bbx_xys[:, :, camera_idx]  # (P, L, 3)
            bbx_xys = rearrange(bbx_xys, "p l c -> (p l) c")

            camera_frames = [f for f in sv.get_video_frames_generator(video_path)] * P

            camera_imgfeat = extractor.extract_video_features(
                camera_frames, bbx_xys
            )  # (P*L, 1024)
            camera_imgfeat = rearrange(
                camera_imgfeat, "(p l) c -> p l c", p=P, l=L
            )  # (P, L, 1024)

            sequence_imgfeat[:, :, camera_idx] = camera_imgfeat

        torch.save(sequence_imgfeat, out_dir / f"{sequence.sequence_name}.pt")


if __name__ == "__main__":
    process_chi3d()

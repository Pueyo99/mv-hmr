"""Benchmark inference time across different sequence lengths."""
import csv
import logging
import os
import time

import hydra
import torch
from accelerate import Accelerator
from omegaconf import DictConfig, OmegaConf

from src.datasets import H36MDataset
from src.models.mvhmr import MVHMR
from src.utils.bbx import compute_cliff_bbx
from src.utils.keypoints import normalize_kp2d

log = logging.getLogger(__name__)

TARGET_LENGTHS = [100, 200, 300, 500, 750, 1000]
N_REPEATS = 5
MIN_SEQ_LENGTH = 1000


def find_long_sequence(dataset: H36MDataset, min_length: int):
    """Return (sample, actual_L) for the first sequence with L >= min_length."""
    for seq_name in dataset.sequences:
        sample = dataset.get_sequence(seq_name)
        # mask shape: (P, L, C); L is the padded length — count valid frames
        valid_frames = sample["mask"][0, :, 0].sum().item()
        if valid_frames >= min_length:
            log.info(f"Using sequence '{seq_name}' with {int(valid_frames)} valid frames")
            return sample, int(valid_frames)
    return None, 0


def prepare_inputs(sample, length: int, device: torch.device):
    """Slice all inputs to `length` frames and move to device."""
    def to(t):
        return t.to(device) if isinstance(t, torch.Tensor) else t

    joints_2d = to(sample["joints_2d"][:, :length])      # (P, L, C, 17, 2)
    bbx_xys   = to(sample["bbx_xys"][:, :length])         # (P, L, C, 3)
    intrinsics = to(sample["intrinsics"][:, :length])      # (P, L, C, 3, 3)
    extrinsics = to(sample["extrinsics"][:, :length])      # (P, L, C, 3, 4)
    img_size   = to(sample["img_size"][:, :length])        # (P, L, C, 2)
    imgfeat    = to(sample["imgfeat"][:, :length])         # (P, L, C, 1024)
    mask       = to(sample["mask"][:, :length])            # (P, L, C)

    conf = torch.ones(*joints_2d.shape[:-1], 1, device=device)
    kps_2d = torch.cat([joints_2d, conf], dim=-1)          # (P, L, C, 17, 3)
    keypoints = normalize_kp2d(kps_2d, bbx_xys)
    keypoints[~mask] = 0

    cliffcam = compute_cliff_bbx(bbx_xys, intrinsics)     # (P, L, C, 3)

    return dict(
        keypoints=keypoints,
        cliffcam=cliffcam,
        imgfeat=imgfeat,
        E=extrinsics,
        K=intrinsics,
        img_size=img_size,
        bbx_xys=bbx_xys,
        mask=mask,
    )


@torch.no_grad()
def time_forward(model: MVHMR, inputs: dict, n_repeats: int, device: torch.device):
    """Run `n_repeats` forward passes and return (mean_seconds, std_seconds)."""
    use_cuda = device.type == "cuda"

    # Warmup
    _ = model(**inputs)
    if use_cuda:
        torch.cuda.synchronize()

    times = []
    for _ in range(n_repeats):
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(**inputs)
        if use_cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    t = torch.tensor(times)
    return t.mean().item(), t.std().item()


@hydra.main(version_base=None, config_path="src/configs", config_name="eval")
def main(cfg: DictConfig) -> None:
    log.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    if cfg.eval.checkpoint is None:
        raise ValueError("eval.checkpoint is required")

    n_repeats = cfg.get("benchmark", {}).get("n_repeats", N_REPEATS)
    lengths = list(cfg.get("benchmark", {}).get("lengths", TARGET_LENGTHS))

    accelerator = Accelerator()
    device = accelerator.device
    log.info(f"Device: {device}")

    # Build model and load checkpoint
    log.info("Building model...")
    model = MVHMR(**cfg.model).to(device)
    model = accelerator.prepare(model)
    model.eval()

    log.info(f"Loading checkpoint from {cfg.eval.checkpoint}")
    if not os.path.exists(cfg.eval.checkpoint):
        raise ValueError(f"Checkpoint not found: {cfg.eval.checkpoint}")
    accelerator.load_state(cfg.eval.checkpoint)
    log.info("Checkpoint loaded")

    # Find a long sequence
    h36m_root = cfg.datasets.test.h36m.root
    log.info(f"Loading H36M from {h36m_root} (val split, no chunking)...")
    dataset = H36MDataset(root=h36m_root, split="val", chunking=False)

    sample, actual_length = find_long_sequence(dataset, max(lengths))
    if sample is None:
        log.info("No val sequence long enough — trying train split...")
        dataset = H36MDataset(root=h36m_root, split="train", chunking=False)
        sample, actual_length = find_long_sequence(dataset, max(lengths))

    if sample is None:
        raise RuntimeError(
            f"No sequence with >= {max(lengths)} valid frames found in H36M."
        )

    # Filter out lengths that exceed what we have
    lengths = [l for l in lengths if l <= actual_length]
    if not lengths:
        raise RuntimeError(f"Sequence only has {actual_length} frames; no target lengths fit.")

    log.info(f"Benchmarking lengths {lengths} with {n_repeats} repeats each...")

    results = []
    for T in lengths:
        inputs = prepare_inputs(sample, T, device)
        mean_t, std_t = time_forward(model, inputs, n_repeats, device)
        results.append((T, mean_t, std_t))
        log.info(f"  L={T:5d}  {mean_t:.3f} ± {std_t:.3f} s")

    # Pretty table
    print("\n" + "=" * 38)
    print(f"{'Length':>8} | {'Mean (s)':>10} | {'Std (s)':>8}")
    print("-" * 38)
    for T, mean_t, std_t in results:
        print(f"{T:8d} | {mean_t:10.3f} | {std_t:8.4f}")
    print("=" * 38)

    # Save to CSV
    csv_path = os.path.join(os.getcwd(), "benchmark_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["length", "mean_s", "std_s"])
        writer.writerows(results)
    log.info(f"Results saved to {csv_path}")


if __name__ == "__main__":
    main()

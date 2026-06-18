import logging
import os
from pathlib import Path
import cProfile
import pstats

import hydra
import torch
from accelerate import Accelerator
from omegaconf import DictConfig, OmegaConf
from pytorch3d.transforms import rotation_6d_to_matrix, matrix_to_axis_angle
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from src.datasets import Harmony4DDataset, H36MDataset, InterleavedLoader
from src.models.mvhmr import MVHMR
from src.utils.bbx import compute_cliff_bbx
from src.utils.keypoints import normalize_kp2d
from src.utils.postprocess import postprocess as run_postprocess

log = logging.getLogger(__name__)


def build_model(cfg: DictConfig, device: torch.device) -> MVHMR:
    """Construct and initialize the MVHMR model.

    Args:
        cfg: Configuration object
        device: Device to place model on

    Returns:
        Initialized model
    """
    model = MVHMR(**cfg.model)
    model = model.to(device)
    return model


def build_dataloader(cfg: DictConfig) -> InterleavedLoader:
    """Create data loader for evaluation.

    Args:
        cfg: Configuration object

    Returns:
        InterleavedLoader
    """
    loader_kwargs = dict(
        batch_size=cfg.eval.batch_size,
        num_workers=cfg.eval.num_workers,
        shuffle=False,
        pin_memory=True,
    )

    loaders = {}
    dataset_cfg = cfg.datasets.test
    chunk_size = cfg.datasets.chunk_size
    stride = cfg.datasets.stride

    if "harmony4d" in dataset_cfg and dataset_cfg.harmony4d.enabled:
        sub_cam = dataset_cfg.harmony4d.get("subsample_cameras", 0)
        h4d = Harmony4DDataset(
            root=dataset_cfg.harmony4d.root,
            split=cfg.eval.split,
            chunk_size=chunk_size,
            stride=stride,
            subsample_cameras=sub_cam,
            chunking=False,
        )
        loaders["harmony4d"] = DataLoader(h4d, **loader_kwargs)
        log.info(f"Harmony4D eval: {len(h4d)} chunks")

    if "h36m" in dataset_cfg and dataset_cfg.h36m.enabled:
        h36m = H36MDataset(
            root=dataset_cfg.h36m.root,
            split=cfg.eval.split,
            chunk_size=chunk_size,
            stride=stride,
            chunking=False,
        )
        loaders["h36m"] = DataLoader(h36m, **loader_kwargs)
        log.info(f"H36M eval: {len(h36m)} chunks")

    if not loaders:
        raise ValueError("No datasets enabled in eval config")

    return InterleavedLoader(loaders)


def load_checkpoint(model, checkpoint_path: str, accelerator: Accelerator):
    """Load model weights from checkpoint.

    Args:
        model: Model to load weights into
        checkpoint_path: Path to checkpoint directory
        accelerator: Accelerator instance
    """
    if not os.path.exists(checkpoint_path):
        raise ValueError(f"Checkpoint path does not exist: {checkpoint_path}")

    log.info(f"Loading checkpoint from {checkpoint_path}")
    accelerator.load_state(checkpoint_path)
    log.info("Checkpoint loaded successfully")


_DEBUG_SEQUENCE = "03_grappling2/037_grappling2"


@torch.no_grad()
def evaluate_and_save(
    model: MVHMR,
    dataloader: InterleavedLoader,
    output_dir: Path,
    device: torch.device,
    accelerator: Accelerator,
    postprocess: bool = False,
    debug: bool = False,
    postprocess_cfg: dict = None,
):
    """Run evaluation and save predictions for each sequence.

    Args:
        model: The model to evaluate
        dataloader: DataLoader for the validation set
        output_dir: Directory to save predictions
        device: Device to run inference on
        accelerator: Accelerator instance
    """
    model.eval()

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"Predictions will be saved to: {output_dir}")

    pbar = tqdm(
        dataloader,
        desc="Evaluating",
        disable=not accelerator.is_local_main_process,
    )

    pr = cProfile.Profile()
    pr.enable()

    for batch_idx, batch in enumerate(pbar):
        if debug and _DEBUG_SEQUENCE not in batch.sequence_name:
            continue

        # Prepare input observations
        kps_2d = torch.cat(
            [batch["joints_2d"], torch.ones_like(batch["joints_2d"][..., 0:1])],
            dim=-1,
        )
        keypoints = normalize_kp2d(kps_2d, batch["bbx_xys"])
        keypoints[~batch["mask"]] = 0

        # Prepare model input (matching MVHMR.forward signature)
        # Expected args: keypoints, cliffcam, imgfeat, E, K, img_size
        cliffcam = compute_cliff_bbx(batch["bbx_xys"], batch["intrinsics"])
        imgfeat = batch["imgfeat"]

        # Forward pass
        model_output = model(
            keypoints=keypoints,
            cliffcam=cliffcam,
            imgfeat=imgfeat,
            E=batch["extrinsics"],
            K=batch["intrinsics"],
            img_size=batch["img_size"],
            bbx_xys=batch["bbx_xys"],
        )

        # Model now outputs {"smplx": {...}, "camera": {...}}
        # Extract predictions from the new format
        smplx_output = model_output["smplx"]
        camera_output = model_output["camera"]

        # Convert 6D rotation to axis-angle for compatibility with SMPL-X
        # global_orient: (P, L, 6) -> (P, L, 3)
        global_orient_6d = smplx_output["global_orient_w"]  # (P, L, 6)
        global_orient_rotmat = rotation_6d_to_matrix(global_orient_6d)  # (P, L, 3, 3)
        global_orient_aa = matrix_to_axis_angle(global_orient_rotmat)  # (P, L, 3)

        # body_pose: (P, L, 53, 6) -> (P, L, 53, 3) -> (P, L, 159) flattened
        body_pose_6d = smplx_output["body_pose"]  # (P, L, 53, 6)
        body_pose_rotmat = rotation_6d_to_matrix(body_pose_6d)  # (P, L, 53, 3, 3)
        body_pose_aa = matrix_to_axis_angle(body_pose_rotmat)  # (P, L, 53, 3)
        P, L, J, _ = body_pose_aa.shape
        body_pose_flat = body_pose_aa.reshape(P, L, J * 3)  # (P, L, 159)

        # Optional contact-based translation postprocessing
        transl_w = camera_output["transl_w"]  # (P, L, 3)
        if postprocess and "static_conf_logits" in smplx_output:
            pp_inputs = {
                "smpl_params": {
                    "body_pose":     body_pose_aa[:, :, :21].reshape(P, L, 63),
                    "betas":         smplx_output["betas"],
                    "global_orient": global_orient_aa,
                    "transl":        transl_w,
                },
                "static_conf_logits": smplx_output["static_conf_logits"],
                "joints_2d":  batch["joints_2d"].float(),   # (P, L, C, 17, 2)
                "intrinsics": batch["intrinsics"].float(),  # (P, L, C, 3, 3)
                "extrinsics": batch["extrinsics"].float(),  # (P, L, C, 3, 4)
                "bbx_xys":    batch["bbx_xys"].float(),     # (P, L, C, 3)
            }
            pp_cfg = postprocess_cfg or {}
            pp_out = run_postprocess(
                pp_inputs,
                n_iters=pp_cfg.get("n_iters", 100),
                lr=pp_cfg.get("lr", 0.3),
                loss_kp_w=pp_cfg.get("loss_kp_w", 0.5),
                loss_smooth_w=pp_cfg.get("loss_smooth_w", 0.25),
                loss_pose_smooth_w=pp_cfg.get("loss_pose_smooth_w", 0.1),
                loss_interpen_w=pp_cfg.get("loss_interpen_w", 2e3),
                sdf_iters=pp_cfg.get("sdf_iters", 0),
                sdf_mode=pp_cfg.get("sdf_mode", "simplified"),
                sdf_smooth_scale=pp_cfg.get("sdf_smooth_scale", 4.0),
                scene_ptr=batch.ptr,
            )
            transl_w         = pp_out["transl"]
            global_orient_aa = pp_out["global_orient"]
            body_pose_flat   = body_pose_flat.clone()
            body_pose_flat[:, :, :63] = pp_out["body_pose"]

        # Prepare SMPL parameters in world coordinates (in axis-angle format)
        pred_smpl_params_w = {
            "betas": smplx_output["betas"],  # (P, 10) - aggregated across L
            "global_orient": global_orient_aa,  # (P, L, 3) in axis-angle
            "body_pose": body_pose_flat,  # (P, L, 162) in axis-angle, flattened
            "expression": smplx_output["expression"],  # (P, L, 10)
            "transl": transl_w,  # (P, L, 3)
        }

        # Get sequence names from batch
        sequence_names = batch.sequence_name

        # Split predictions by sequence using ptr
        ptr = batch.ptr.cpu().numpy()
        n_sequences = len(ptr) - 1

        for seq_idx in range(n_sequences):
            start_idx = ptr[seq_idx]
            end_idx = ptr[seq_idx + 1]

            # Extract predictions for this sequence
            seq_predictions = {}
            for key, value in pred_smpl_params_w.items():
                # Handle betas differently as it's (P, 10) not (P, L, ...)
                if key == "betas":
                    seq_predictions[key] = value[start_idx:end_idx].cpu()
                else:
                    seq_predictions[key] = value[start_idx:end_idx].cpu()

            # Get sequence name
            seq_name = sequence_names[seq_idx]

            # Save predictions
            output_path = output_dir / f"{seq_name}.pt"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(seq_predictions, output_path)

            if accelerator.is_local_main_process:
                pbar.set_postfix({"last_saved": seq_name})

    pr.disable()
    s = pstats.Stats(pr)
    s.strip_dirs().sort_stats("cumulative").print_stats(20)

    log.info(f"Evaluation complete. Predictions saved to {output_dir}")


@hydra.main(version_base=None, config_path="src/configs", config_name="eval")
def main(cfg: DictConfig) -> None:
    """Main evaluation function."""
    # Print configuration
    log.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    # Validate required parameters
    if cfg.eval.checkpoint is None:
        raise ValueError(
            "Checkpoint path is required. Set it in the config file or via command line: "
            "python evaluate.py eval.checkpoint=/path/to/checkpoint"
        )

    log.info(f"Checkpoint: {cfg.eval.checkpoint}")
    log.info(f"Output directory: {cfg.eval.output_dir}")
    log.info(f"Split: {cfg.eval.split}")

    # Initialize accelerator
    log.info("Initializing accelerator...")
    accelerator = Accelerator()
    device = accelerator.device

    # Build components
    log.info("Building model...")
    model = build_model(cfg, device)

    # Build dataloader
    log.info(f"Loading {cfg.eval.split} dataset...")
    dataloader = build_dataloader(cfg)

    # Prepare with accelerator
    log.info("Preparing with accelerator...")
    model, dataloader = accelerator.prepare(model, dataloader)

    # Prepare DataLoader inside InterleavedLoader
    dataloader.prepare(accelerator)

    # Load checkpoint
    load_checkpoint(model, cfg.eval.checkpoint, accelerator)

    # Run evaluation and save predictions
    log.info("Starting evaluation...")
    output_dir = Path(cfg.eval.output_dir)
    evaluate_and_save(
        model=model,
        dataloader=dataloader,
        output_dir=output_dir,
        device=device,
        accelerator=accelerator,
        postprocess=cfg.eval.get("postprocess", False),
        debug=cfg.eval.get("debug", False),
        postprocess_cfg=dict(cfg.eval.get("postprocess_cfg", {})),
    )

    log.info("Evaluation completed successfully!")


if __name__ == "__main__":
    main()

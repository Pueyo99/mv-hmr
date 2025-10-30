import logging
import os
from pathlib import Path

import hydra
import torch
from accelerate import Accelerator
from omegaconf import DictConfig, OmegaConf
from torch_geometric.loader import DataLoader
from tqdm import tqdm

import src.utils.stats_compose as stats_compose
from src.datasets import CHI3Dataset
from src.models.stam import MultiGVHMR
from src.utils.bbx import compute_cliff_bbx, compute_transl_full_cam
from src.utils.keypoints import normalize_kp2d
from src.utils.normalize import Normalizer
from src.utils.smplx_lite import SmplxLiteV437Coco17

log = logging.getLogger(__name__)


def build_model(cfg: DictConfig, device: torch.device) -> MultiGVHMR:
    """Construct and initialize the GVHMR model.

    Args:
        cfg: Configuration object
        device: Device to place model on

    Returns:
        Initialized model
    """
    model = MultiGVHMR(**cfg.model)
    model = model.to(device)
    return model


def build_dataloader(cfg: DictConfig) -> DataLoader:
    """Create data loader for evaluation.

    Args:
        cfg: Configuration object

    Returns:
        DataLoader
    """
    dataset = CHI3Dataset(root=cfg.eval.dataset_root, split=cfg.eval.split)

    return DataLoader(
        dataset,
        batch_size=cfg.eval.batch_size,
        num_workers=cfg.eval.num_workers,
        shuffle=False,
        pin_memory=True,
    )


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


@torch.no_grad()
def evaluate_and_save(
    model: MultiGVHMR,
    dataloader: DataLoader,
    normalizer: Normalizer,
    output_dir: Path,
    device: torch.device,
    accelerator: Accelerator,
):
    """Run evaluation and save predictions for each sequence.

    Args:
        model: The model to evaluate
        dataloader: DataLoader for the validation set
        normalizer: Normalizer for denormalizing predictions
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

    for batch_idx, batch in enumerate(pbar):
        # Prepare input observations
        kps_2d = torch.cat(
            [batch["joints_2d"], torch.ones_like(batch["joints_2d"][..., 0:1])],
            dim=-1,
        )
        obs = normalize_kp2d(kps_2d, batch["bbx_xys"])
        obs[~batch["mask"]] = 0

        # Prepare model input
        model_input = {
            "obs": obs,
            "f_cliffcam": compute_cliff_bbx(batch["bbx_xys"], batch["intrinsics"]),
            "f_imgseq": batch["imgfeat"],
            "E": batch["extrinsics"],
            "K": batch["intrinsics"],
            "img_size": batch["img_size"],
        }

        for k, v in model_input.items():
            print(k, v.shape)

        # Forward pass
        model_output = model(**model_input)

        # Denormalize predictions
        decode_dict = normalizer.denormalize(
            model_output["pred_pose"],
            model_output["pred_betas"],
        )

        # Construct pred_smpl_params_incam
        pred_smpl_params_incam = {
            "body_pose": decode_dict["body_pose"],  # (P, L, C, 63)
            "betas": decode_dict["betas"],  # (P, L, C, 10)
            "global_orient": decode_dict["global_orient"],  # (P, L, C, 3)
            "transl": compute_transl_full_cam(
                model_output["pred_cam"], batch["bbx_xys"], batch["intrinsics"]
            ),  # (P, L, C, 3)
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
            seq_predictions = {
                key: value[start_idx:end_idx].cpu()
                for key, value in pred_smpl_params_incam.items()
            }

            # Get sequence name
            seq_name = sequence_names[seq_idx]

            # Save predictions
            output_path = output_dir / f"{seq_name}.pt"
            torch.save(seq_predictions, output_path)

            if accelerator.is_local_main_process:
                pbar.set_postfix({"last_saved": seq_name})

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
    log.info(f"Dataset root: {cfg.eval.dataset_root}")
    log.info(f"Split: {cfg.eval.split}")

    # Initialize accelerator
    log.info("Initializing accelerator...")
    accelerator = Accelerator()
    device = accelerator.device

    # Build components
    log.info("Building model and components...")
    smplx = SmplxLiteV437Coco17().to(device)
    normalizer = Normalizer(device)
    model = build_model(cfg, device)

    # Build dataloader
    log.info(f"Loading {cfg.eval.split} dataset...")
    dataloader = build_dataloader(cfg)

    # Prepare with accelerator
    log.info("Preparing with accelerator...")
    model, dataloader = accelerator.prepare(model, dataloader)

    # Load checkpoint
    load_checkpoint(model, cfg.eval.checkpoint, accelerator)

    # Run evaluation and save predictions
    log.info("Starting evaluation...")
    output_dir = Path(cfg.eval.output_dir)
    evaluate_and_save(
        model=model,
        dataloader=dataloader,
        normalizer=normalizer,
        output_dir=output_dir,
        device=device,
        accelerator=accelerator,
    )

    log.info("Evaluation completed successfully!")


if __name__ == "__main__":
    main()

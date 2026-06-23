import logging
import os
import random
from pathlib import Path
from typing import Any, Dict

import hydra
import numpy as np
import torch
import wandb
from accelerate import Accelerator
from accelerate.utils import set_seed as accelerate_set_seed
from omegaconf import DictConfig, OmegaConf
from schedulefree import AdamWScheduleFree
from torch_geometric.loader import DataLoader

# Prevent DataLoader multiprocessing from running out of file descriptors (ancdata error)
torch.multiprocessing.set_sharing_strategy("file_system")

from src.datasets import CHI3Dataset, Harmony4DDataset, H36MDataset, EgoHumansDataset, InterleavedLoader
from src.smplx_loss import SMPLXLoss
from src.metrics import SMPLMetric
from src.models.mvhmr import MVHMR
from src.trainer import Trainer
from src.utils.normalize import Normalizer
from src.utils.smplx_layer import SMPLXLayer

log = logging.getLogger(__name__)


def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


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


def build_optimizer(cfg: DictConfig, model: torch.nn.Module) -> torch.optim.Optimizer:
    """Initialize the optimizer with specified parameters.

    Args:
        cfg: Configuration object
        model: Model whose parameters to optimize

    Returns:
        Optimizer
    """
    return AdamWScheduleFree(
        model.parameters(),
        **cfg.train.optimizer,
    )


def build_scheduler(
    cfg: DictConfig, optimizer: torch.optim.Optimizer
) -> torch.optim.lr_scheduler._LRScheduler:
    """Initialize the learning rate scheduler.

    Args:
        cfg: Configuration object
        optimizer: Optimizer to schedule

    Returns:
        Learning rate scheduler
    """
    return torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[200, 350],
        gamma=0.5,
    )


def build_dataloader(cfg: DictConfig, split: str) -> InterleavedLoader:
    """Create interleaved data loader from all enabled datasets.

    Args:
        cfg: Configuration object
        split: Dataset split ('train' or 'val')

    Returns:
        InterleavedLoader wrapping per-dataset DataLoaders
    """
    batch_size = cfg.train.batch_size if split == "train" else cfg.val.batch_size
    loader_kwargs = dict(
        num_workers=cfg.train.num_workers,
        shuffle=(split == "train"),
        pin_memory=False,
        persistent_workers=False,
        prefetch_factor=4 if cfg.train.num_workers > 0 else None,
    )

    loaders = {}
    dataset_cfg = cfg.datasets.train if split == "train" else cfg.datasets.val
    chunk_size = cfg.datasets.chunk_size
    stride = cfg.datasets.stride
    use_detections = cfg.datasets.use_detections


    if "chi3d" in dataset_cfg and dataset_cfg.chi3d.enabled:
        if split == "train":
            chi3d = CHI3Dataset(
                root=dataset_cfg.chi3d.root,
                split=split,
                chunk_size=chunk_size,
                stride=stride,
                use_detections=use_detections,
            )
            loaders["chi3d"] = DataLoader(chi3d, **loader_kwargs, batch_size=batch_size)
            log.info(f"CHI3D {split}: {len(chi3d)} chunks")
        else:
            log.warning("CHI3D is strictly for training. Skipping for validation.")

    if "harmony4d" in dataset_cfg and dataset_cfg.harmony4d.enabled:
        sub_cam = dataset_cfg.harmony4d.get("subsample_cameras", 0)
        h4d = Harmony4DDataset(
            root=dataset_cfg.harmony4d.root,
            split=split,
            chunk_size=chunk_size,
            stride=stride,
            use_detections=use_detections,
            subsample_cameras=sub_cam,
        )
        loaders["harmony4d"] = DataLoader(h4d, **loader_kwargs, batch_size=batch_size)
        log.info(f"Harmony4D {split}: {len(h4d)} chunks")

    if "h36m" in dataset_cfg and dataset_cfg.h36m.enabled:
        h36m = H36MDataset(
            root=dataset_cfg.h36m.root,
            split=split,
            chunk_size=chunk_size,
            stride=stride,
            use_detections=use_detections,
        )
        loaders["h36m"] = DataLoader(h36m, **loader_kwargs, batch_size=batch_size * 2)
        log.info(f"H36M {split}: {len(h36m)} chunks")

    if "egohumans" in dataset_cfg and dataset_cfg.egohumans.enabled:
        sub_cam = dataset_cfg.egohumans.get("subsample_cameras", 0)
        egohumans = EgoHumansDataset(
            root=dataset_cfg.egohumans.root,
            split=split,
            chunk_size=chunk_size,
            stride=stride,
            use_detections=use_detections,
            subsample_cameras=sub_cam,
        )
        loaders["egohumans"] = DataLoader(
            egohumans, **loader_kwargs, batch_size=batch_size // 2
        )
        log.info(f"EgoHumans {split}: {len(egohumans)} chunks")

    if not loaders:
        raise ValueError(f"No datasets enabled in config for split {split}")

    return InterleavedLoader(loaders)


def log_metrics(
    metrics: Dict[str, Any],
    epoch: int,
    prefix: str,
    cfg: DictConfig,
    accelerator: Accelerator,
):
    """Log metrics to wandb with proper prefixing.

    Args:
        metrics: Dictionary of metrics to log
        epoch: Current epoch number
        prefix: Prefix for the metrics (train, val)
        cfg: Configuration object
        accelerator: Accelerator instance
    """
    if cfg.wandb.enabled and accelerator.is_main_process:
        # Process metrics to ensure they're in the right format for wandb
        processed_metrics = {}
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                value = value.item()

            # Add appropriate prefix based on whether it's epoch or step metrics
            metric_key = f"{prefix}_epoch/{key}"
            processed_metrics[metric_key] = value

        # Add global step information
        processed_metrics["epoch"] = epoch

        # Log to wandb
        wandb.log(processed_metrics)


@hydra.main(version_base=None, config_path="src/configs", config_name="train")
def main(cfg: DictConfig) -> None:
    """Main function to run the training."""
    # Print configuration
    log.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    # Set up experiment directory
    experiment_dir = Path(cfg.experiment.output_dir) / cfg.experiment.name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = experiment_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    # Save full configuration
    config_path = experiment_dir / "config.yaml"
    with open(config_path, "w") as f:
        f.write(OmegaConf.to_yaml(cfg))
    log.info(f"Configuration saved to {config_path}")

    # Set random seed for reproducibility
    set_seed(cfg.train.seed)

    # Initialize accelerator
    log.info("Initializing accelerator...")
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.train.grad_acc_steps,
        mixed_precision="fp16",  # Enable automatic mixed precision training
    )
    accelerate_set_seed(cfg.train.seed)
    device = accelerator.device
    log.info(f"Using mixed precision: {accelerator.mixed_precision}")

    # Initialize wandb if enabled
    if cfg.wandb.enabled and accelerator.is_main_process:
        wandb.init(
            project=cfg.wandb.project,
            name=cfg.experiment.name,
            config=OmegaConf.to_container(cfg, resolve=True),
            dir=str(cfg.experiment.output_dir),
            mode=cfg.wandb.mode,
        )

    # Build components
    log.info("Building model and components...")
    smplx = SMPLXLayer().to(device)
    normalizer = Normalizer(device)

    model = build_model(cfg, device)
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)
    loss = SMPLXLoss(
        cfg.weights,
        smplx=smplx,
        interpen_start_epoch=cfg.weights.get("interpen_start_epoch", 30),
    ).to(device)

    train_loader = build_dataloader(cfg, split="train")
    val_loader = build_dataloader(cfg, split="val")
    metrics = SMPLMetric(smplx).to(device)

    # Prepare with accelerator
    log.info("Preparing with accelerator...")
    (
        model,
        optimizer,
        scheduler,
        metrics,
    ) = accelerator.prepare(
        model,
        optimizer,
        scheduler,
        metrics,
    )

    # Prepare DataLoaders inside InterleavedLoaders separately
    train_loader.prepare(accelerator)
    val_loader.prepare(accelerator)

    # Initialize trainer
    log.info("Initializing trainer...")
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        loss=loss,
        smplx=smplx,
        normalizer=normalizer,
        metrics=metrics,
        accelerator=accelerator,
        cfg=cfg,
    )

    # Training state
    current_epoch = 0
    best_val_loss = float("inf")
    steps_without_improvement = 0

    # Load checkpoint if resuming
    if cfg.train.resume_from:
        log.info(f"Resuming training from checkpoint: {cfg.train.resume_from}")
        training_state = trainer.load_checkpoint(cfg.train.resume_from)

        if training_state:
            current_epoch = training_state.get("epoch", 0) + 1  # Start from next epoch
            best_val_loss = training_state.get("best_val_loss", float("inf"))
            steps_without_improvement = training_state.get(
                "steps_without_improvement", 0
            )
            log.info(
                f"Resuming from epoch {current_epoch}, best_val_loss={best_val_loss:.4f}"
            )
        else:
            log.warning("Could not load training state, starting from epoch 0")
            # Model and optimizer are still loaded, just state tracking is reset

    # Train the model
    log.info("Starting training...")
    try:
        for epoch in range(current_epoch, cfg.train.num_epochs):
            log.info(f"Starting epoch {epoch}/{cfg.train.num_epochs}")

            # Training phase
            train_metrics = trainer.train_epoch(epoch)
            log_metrics(train_metrics, epoch, "train", cfg, accelerator)

            # Validation phase
            if epoch % cfg.val.val_freq == 0:
                val_metrics = trainer.validate_epoch(epoch)
                log_metrics(val_metrics, epoch, "val", cfg, accelerator)

                # val_loss = torch.sum(
                #     torch.stack([metric for metric in val_metrics.values()])
                # )
                val_loss = val_metrics["pve"] + val_metrics["mpjpe"] + val_metrics["pa_mpjpe"]

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    training_state = {
                        "epoch": epoch,
                        "best_val_loss": float(best_val_loss),
                        "steps_without_improvement": steps_without_improvement,
                    }
                    trainer.save_checkpoint("best", str(experiment_dir), training_state)
                    steps_without_improvement = 0
                else:
                    steps_without_improvement += 1

                # Early stopping check
                if (
                    cfg.val.patience > 0
                    and steps_without_improvement >= cfg.val.patience
                ):
                    log.info(f"Early stopping triggered after {epoch} epochs")
                    break

            # Log learning rate
            if cfg.wandb.enabled and accelerator.is_main_process:
                wandb.log({"lr": optimizer.param_groups[0]["lr"], "epoch": epoch})

            # Save checkpoints
            training_state = {
                "epoch": epoch,
                "best_val_loss": float(best_val_loss),
                "steps_without_improvement": steps_without_improvement,
            }
            if epoch % cfg.train.checkpoint_freq == 0 and epoch > 0:
                trainer.save_checkpoint(
                    f"epoch_{epoch}", str(experiment_dir), training_state
                )
            elif epoch == cfg.train.num_epochs - 1:
                trainer.save_checkpoint("final", str(experiment_dir), training_state)

    except KeyboardInterrupt:
        log.info("Training interrupted by user. Saving checkpoint...")
        training_state = {
            "epoch": epoch if "epoch" in locals() else current_epoch,
            "best_val_loss": float(best_val_loss),
            "steps_without_improvement": steps_without_improvement,
        }
        trainer.save_checkpoint("interrupted", str(experiment_dir), training_state)
    except Exception as e:
        log.exception(f"Training failed with error: {e}")
        if cfg.wandb.enabled:
            wandb.finish(1)  # Exit code 1 indicates error
        raise

    log.info("Training completed successfully!")

    # Close wandb
    if cfg.wandb.enabled:
        wandb.finish(0)  # Exit code 0 indicates success


if __name__ == "__main__":
    main()

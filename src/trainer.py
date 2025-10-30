import logging
import os
from collections import defaultdict
from typing import Any, Dict

import torch
from omegaconf import DictConfig
from tqdm import tqdm

from src.utils.augment import (
    get_invisible_legs_mask,
    get_visible_mask,
    get_wham_aug_kp3d,
    randomly_modify_hands_legs,
)
from src.utils.bbx import compute_cliff_bbx, compute_transl_full_cam
from src.utils.keypoints import multicam_3d_to_2d, normalize_kp2d
from src.utils.net import randomly_set_null_condition


class Trainer:
    def __init__(
        self,
        model,
        optimizer,
        scheduler,
        train_loader,
        val_loader,
        losses: Dict[str, Any],
        smplx,
        normalizer,
        metrics,
        accelerator,
        cfg: DictConfig,
    ):
        """Initialize the trainer with pre-built components.

        Args:
            model: The model to train
            optimizer: The optimizer
            scheduler: Learning rate scheduler
            train_loader: Training data loader
            val_loader: Validation data loader
            losses: Dictionary of loss functions
            smplx: SMPL-X model
            normalizer: Data normalizer
            metrics: Metrics calculator
            accelerator: HuggingFace Accelerator
            cfg: Hydra configuration object
        """
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.simple_loss = losses["simple"]
        self.incam_loss = losses["incam"]
        self.world_loss = losses["world"]
        self.inter_dist_loss = losses["inter_dist"]
        self.smplx = smplx
        self.normalizer = normalizer
        self.metrics = metrics
        self.accelerator = accelerator
        self.cfg = cfg
        self.device = accelerator.device
        self.log = logging.getLogger(__name__)

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one epoch of training.

        Args:
            epoch: Current epoch number

        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        self.optimizer.train()

        epoch_metrics = defaultdict(float)
        epoch_samples = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"Training epoch {epoch}",
            disable=not self.accelerator.is_local_main_process,
        )
        for batch_idx, batch in enumerate(pbar):
            with self.accelerator.accumulate(self.model):
                outputs = dict()

                batch, f_condition = self._prepare_batch(batch, split="train")

                # Forward pass
                self.optimizer.zero_grad()

                model_output = self.model(
                    **f_condition,
                    edge_index=batch.edge_index,
                    E=batch["extrinsics"],
                    K=batch["intrinsics"],
                    img_size=batch["img_size"],
                )

                decode_dict = self.normalizer.denormalize(
                    model_output["pred_pose"],
                    model_output["pred_betas"],
                )

                outputs.update(
                    {"model_output": model_output, "decode_dict": decode_dict}
                )

                outputs["pred_smpl_params_incam"] = {
                    "body_pose": decode_dict["body_pose"],  # (B, L, P, 63)
                    "betas": decode_dict["betas"],  # (B, L, P, 10)
                    "global_orient": decode_dict["global_orient"],  # (B, L, P, 3)
                    "transl": compute_transl_full_cam(
                        model_output["pred_cam"], batch["bbx_xys"], batch["intrinsics"]
                    ),
                }

                # Compute loss
                loss, loss_dict = self._compute_loss(batch, outputs)

                if torch.isnan(loss).any():
                    print(batch.sequence_name)
                    raise ValueError("NaN in loss")

                outputs["loss"] = loss
                outputs.update(loss_dict)

                # Backward pass and optimization
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients and self.cfg.train.grad_clip > 0:
                    self.accelerator.clip_grad_norm_(
                        self.model.parameters(), self.cfg.train.grad_clip
                    )

                self.optimizer.step()

                # Update epoch metrics
                batch_size = batch["mask"].shape[0]
                epoch_samples += batch_size
                for k, v in loss_dict.items():
                    if isinstance(v, torch.Tensor):
                        epoch_metrics[k] += v.item() * batch_size
                epoch_metrics["loss"] += loss.item() * batch_size

                # Update progress bar
                pbar.set_postfix(
                    {
                        "loss": loss.item(),
                    }
                )

        # Compute average epoch metrics
        for k in epoch_metrics.keys():
            epoch_metrics[k] /= epoch_samples if epoch_samples > 0 else 1

        return epoch_metrics

    def validate_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one epoch of validation.

        Args:
            epoch: Current epoch number

        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        self.optimizer.eval()

        with torch.no_grad():
            pbar = tqdm(
                self.val_loader,
                desc=f"Validation epoch {epoch}",
                disable=not self.accelerator.is_local_main_process,
            )
            for batch_idx, batch in enumerate(pbar):
                outputs = dict()

                kps_2d = torch.cat(
                    [batch["joints_2d"], torch.ones_like(batch["joints_2d"][..., 0:1])],
                    dim=-1,
                )
                obs = normalize_kp2d(kps_2d, batch["bbx_xys"])
                obs[~batch["mask"]] = 0

                model_input = {
                    "obs": obs,
                    "f_cliffcam": compute_cliff_bbx(
                        batch["bbx_xys"], batch["intrinsics"]
                    ),
                    "f_imgseq": batch["imgfeat"],
                    "edge_index": batch.edge_index,
                    "E": batch["extrinsics"],
                    "K": batch["intrinsics"],
                    "img_size": batch["img_size"],
                }

                model_output = self.model(**model_input)

                decode_dict = self.normalizer.denormalize(
                    model_output["pred_pose"],
                    model_output["pred_betas"],
                )

                outputs.update(
                    {"model_output": model_output, "decode_dict": decode_dict}
                )

                outputs["pred_smpl_params_incam"] = {
                    "body_pose": decode_dict["body_pose"],  # (B, L, P, 63)
                    "betas": decode_dict["betas"],  # (B, L, P, 10)
                    "global_orient": decode_dict["global_orient"],  # (B, L, P, 3)
                    "transl": compute_transl_full_cam(
                        model_output["pred_cam"], batch["bbx_xys"], batch["intrinsics"]
                    ),
                }

                self.metrics.update(
                    outputs["pred_smpl_params_incam"],
                    batch["smpl_params_c"],
                    batch["mask"],
                    batch["ptr"],
                )

            val_metrics = self.metrics.compute()
            self.metrics.reset()

        return val_metrics

    def _prepare_batch(self, batch: Dict[str, Any], split: str) -> Dict[dict, dict]:
        # Implementation remains the same as in original code
        P, L, C = batch["mask"].shape

        # Create augmented noisy-obs : gt_j3d(coco17)
        with torch.no_grad():
            gt_verts437, gt_j3d = self.smplx(**batch["smpl_params_c"])
            root_ = gt_j3d[..., [11, 12], :].mean(-2, keepdim=True)
            batch["gt_j3d"] = gt_j3d
            batch["gt_cr_coco17"] = gt_j3d - root_
            batch["gt_c_verts437"] = gt_verts437
            batch["gt_cr_verts437"] = gt_verts437 - root_

        noisy_j3d = gt_j3d + get_wham_aug_kp3d(gt_j3d.shape[:3]).cuda()
        noisy_j3d = randomly_modify_hands_legs(noisy_j3d).cuda()

        obs_i_j2d = multicam_3d_to_2d(noisy_j3d, batch["intrinsics"])

        j2d_visible_mask = get_visible_mask(gt_j3d.shape[:3]).cuda()  # (B, L, P, J)
        # Set close-to-image-plane points as invisible
        j2d_visible_mask[noisy_j3d[..., 2] < 0.3] = False

        # Set both legs as invisible for a period
        legs_invisible_mask = get_invisible_legs_mask(gt_j3d.shape[:3]).cuda()
        j2d_visible_mask[legs_invisible_mask] = False

        obs_kp2d = torch.cat(
            [obs_i_j2d, j2d_visible_mask[:, :, :, :, None].float()], dim=-1
        )

        obs = normalize_kp2d(obs_kp2d, batch["bbx_xys"])  # (P, L, C, J, 3)
        obs[~j2d_visible_mask] = 0  # if not visible, set to (0,0,0)
        batch["obs"] = obs

        # Set untrusted frames to False
        batch["obs"][~batch["mask"]] = 0

        cliff_cam = compute_cliff_bbx(
            batch["bbx_xys"], batch["intrinsics"]
        )  # (B, L, P, 3)

        f_condition = {
            "obs": batch["obs"],  # (B, L, P, J, 3)
            "f_cliffcam": cliff_cam,  # (B, L, P, 3)
            "f_imgseq": batch["imgfeat"],  # (B, L, P, C=1024)
            # "mask": batch["mask"],
        }

        f_condition = randomly_set_null_condition(f_condition, 0.1)

        return batch, f_condition

    def _compute_loss(self, inputs: dict, outputs: dict) -> tuple:
        targets = self.normalizer.normalize(inputs["smpl_params_c"])
        preds = (
            outputs["model_output"]["pred_pose"],
            outputs["model_output"]["pred_betas"],
        )
        mask = inputs["mask"]

        simple_loss = self.simple_loss(targets, preds, mask)
        incam_loss, incam_loss_dict = self.incam_loss(inputs, outputs)
        inter_dist_loss = self.inter_dist_loss(
            preds=outputs["pred_smpl_params_incam"],
            targets=inputs["smpl_params_c"],
            ptr=inputs["ptr"],
        )
        world_loss, world_dict = self.world_loss(
            outputs["pred_smpl_params_incam"],
            inputs["smpl_params_w"],
            inputs["extrinsics"],
        )

        loss = simple_loss + incam_loss + inter_dist_loss + world_loss
        loss_dict = incam_loss_dict
        loss_dict["simple"] = simple_loss
        loss_dict["inter_dist"] = inter_dist_loss
        loss_dict.update(world_dict)

        return loss, loss_dict

    def save_checkpoint(
        self, checkpoint_name: str, output_dir: str, training_state: dict = None
    ):
        """Save a checkpoint of the current training state.

        Args:
            checkpoint_name: Name of the checkpoint
            output_dir: Directory to save the checkpoint
            training_state: Optional dictionary containing training state (epoch, best_val_loss, etc.)
        """
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            checkpoint_path = os.path.join(output_dir, "checkpoints", checkpoint_name)
            os.makedirs(checkpoint_path, exist_ok=True)
            self.accelerator.save_state(checkpoint_path, safe_serialization=False)

            # Save additional training state if provided
            if training_state is not None:
                import json

                state_path = os.path.join(checkpoint_path, "training_state.json")
                with open(state_path, "w") as f:
                    json.dump(training_state, f)

    def load_checkpoint(self, checkpoint_path: str):
        """Load a checkpoint and restore model/optimizer state.

        Args:
            checkpoint_path: Path to the checkpoint directory

        Returns:
            Dictionary containing training state (epoch, best_val_loss, etc.) if available, else None
        """
        if not os.path.exists(checkpoint_path):
            raise ValueError(f"Checkpoint path does not exist: {checkpoint_path}")

        self.log.info(f"Loading checkpoint from {checkpoint_path}")
        self.accelerator.load_state(checkpoint_path)

        # Load additional training state if available
        import json

        state_path = os.path.join(checkpoint_path, "training_state.json")
        if os.path.exists(state_path):
            with open(state_path, "r") as f:
                training_state = json.load(f)
            self.log.info(f"Loaded training state: {training_state}")
            return training_state
        else:
            self.log.warning("No training_state.json found in checkpoint")
            return None

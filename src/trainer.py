import logging
import os
from collections import defaultdict
from typing import Any, Dict

import torch
import torch.nn as nn
from omegaconf import DictConfig
from tqdm import tqdm

from src.utils.bbx import compute_cliff_bbx
from src.utils.keypoints import multicam_3d_to_2d, normalize_kp2d


class Trainer:
    def __init__(
        self,
        model,
        optimizer,
        scheduler,
        train_loader,
        val_loader,
        loss: nn.Module,
        smplx: nn.Module,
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
        self.loss = loss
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
                batch, model_input = self._prepare_batch(batch)

                # Forward pass
                self.optimizer.zero_grad()

                model_output = self.model(
                    **model_input,
                    E=batch["extrinsics"],
                    K=batch["intrinsics"],
                    img_size=batch["img_size"],
                    bbx_xys=batch["bbx_xys"],
                    mask=batch["mask"],
                    ptr=batch["ptr"],
                )

                # Compute loss
                loss, loss_dict = self._compute_loss(batch, model_output, epoch)

                if True and (torch.isnan(loss).any() or torch.isinf(loss).any()):
                    print("s:", model_output["camera"]["weak_cam"][..., 0].mean())
                    print("tx:", model_output["camera"]["weak_cam"][..., 1].mean())
                    print("ty:", model_output["camera"]["weak_cam"][..., 2].mean())
                    print("Tx:", model_output["camera"]["transl_c"][..., 0].mean())
                    print("Ty:", model_output["camera"]["transl_c"][..., 1].mean())
                    print("Tz:", model_output["camera"]["transl_c"][..., 2].mean())
                    # ===== NaN DEBUGGING: Check model outputs =====
                    nan_in_model = False
                    print(f"\\n[Iteration {batch_idx}] Checking model outputs...")

                    # Check SMPL-X predictions
                    for key, value in model_output["smplx"].items():
                        if isinstance(value, torch.Tensor):
                            if torch.isnan(value).any():
                                print(
                                    f"  ❌ NaN detected in model_output['smplx']['{key}']"
                                )
                                print(
                                    f"     Shape: {value.shape}, NaN count: {torch.isnan(value).sum().item()}"
                                )
                                nan_in_model = True
                            else:
                                print(
                                    f"  ✓ model_output['smplx']['{key}'] - OK (min: {value.min().item():.4f}, max: {value.max().item():.4f})"
                                )

                    # Check camera predictions
                    for key, value in model_output["camera"].items():
                        if isinstance(value, torch.Tensor):
                            if torch.isnan(value).any():
                                print(
                                    f"  ❌ NaN detected in model_output['camera']['{key}']"
                                )
                                print(
                                    f"     Shape: {value.shape}, NaN count: {torch.isnan(value).sum().item()}"
                                )
                                nan_in_model = True
                            else:
                                print(
                                    f"  ✓ model_output['camera']['{key}'] - OK (min: {value.min().item():.4f}, max: {value.max().item():.4f})"
                                )

                    if nan_in_model:
                        print(
                            f"\\n🚨 NaN detected in MODEL OUTPUT at iteration {batch_idx}"
                        )
                        print(f"   Sequence: {batch.get('sequence_name')}")
                        raise ValueError("NaN in model output")

                    print(f"  ✅ All model outputs are valid (no NaN)")


                nan_in_loss = False
                if True and (torch.isnan(loss).any() or torch.isinf(loss).any()):
                    # ===== NaN DEBUGGING: Check loss components =====
                    print(f"\n[Iteration {batch_idx}] Checking loss components...")

                    for key, value in loss_dict.items():
                        if isinstance(value, torch.Tensor):
                            if torch.isnan(value).any() or torch.isinf(value).any():
                                status = "NaN" if torch.isnan(value).any() else "Inf"
                                print(f"  ❌ {status} detected in loss_dict['{key}']")
                                print(
                                    f"     Value: {value.item() if value.numel() == 1 else value}"
                                )
                                nan_in_loss = True
                            else:
                                print(f"  ✓ loss_dict['{key}'] = {value.item():.6f}")

                if torch.isnan(loss).any() or torch.isinf(loss).any():
                    print(
                        f"\n🚨 NaN/Inf detected in TOTAL LOSS at iteration {batch_idx}"
                    )
                    print(f"   Total loss value: {loss.item()}")
                    print(
                        f"   Sequence: {batch.sequence_name if hasattr(batch, 'sequence_name') else 'unknown'}"
                    )
                    nan_in_loss = True

                if nan_in_loss:
                    raise ValueError("NaN in loss computation")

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

        # Synchronize all processes before returning
        self.accelerator.wait_for_everyone()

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
                # Prepare validation input (same as training but without augmentation)
                batch, model_input = self._prepare_batch(batch)

                model_output = self.model(
                    **model_input,
                    E=batch["extrinsics"],
                    K=batch["intrinsics"],
                    img_size=batch["img_size"],
                    bbx_xys=batch.get("bbx_xys"),
                    mask=batch["mask"],
                    ptr=batch["ptr"],
                )

                # Convert predictions from 6D rotation to axis-angle for metrics
                model_output_aa = self._convert_to_axis_angle(model_output)

                self.metrics.update(
                    model_output_aa,
                    batch["smpl_params_w"],
                    batch["mask"],
                    batch["ptr"],
                    batch["extrinsics"],
                )

            val_metrics = self.metrics.compute()
            self.metrics.reset()

        # Synchronize all processes before returning
        self.accelerator.wait_for_everyone()

        return val_metrics

    def _prepare_batch(self, batch: Dict[str, Any]) -> Dict[dict, dict]:
        """Prepare batch for model input.

        Args:
            batch: Data batch from dataset

        Returns:
            batch: Original batch (potentially modified)
            model_input: Dictionary with model inputs (keypoints, cliffcam, imgfeat)
        """
        P, L, C = batch["mask"].shape

        # Get ground truth 2D keypoints by projecting 3D joints to camera views
        # with torch.no_grad():
        #    _, gt_j3d = self.smplx(**batch["smpl_params_c"])

        joints_2d = batch["joints_2d"]
        confidence = batch["confidence_scores"].unsqueeze(-1)
        kps_with_conf = torch.cat([joints_2d, confidence], dim=-1)  # (P, L, C, 17, 3)

        # Normalize keypoints to [0, 1] with respect to bounding boxes
        normalized_kps = normalize_kp2d(
            kps_with_conf, batch["bbx_xys"]
        )  # (P, L, C, 17, 3)

        # Set untrusted frames to zero (where mask is False)
        normalized_kps[~batch["mask"]] = 0

        # Compute CLIFF camera parameters
        cliff_cam = compute_cliff_bbx(
            batch["bbx_xys"], batch["intrinsics"]
        )  # (P, L, C, 3)

        # Prepare model input
        model_input = {
            "keypoints": normalized_kps,  # (P, L, C, 17, 3)
            "cliffcam": cliff_cam,  # (P, L, C, 3)
            "imgfeat": batch["imgfeat"],  # (P, L, C, 1024)
        }

        return batch, model_input

    def _compute_loss(self, inputs: dict, outputs: dict, epoch: int) -> tuple:
        """Compute loss for SMPL-X parameters.

        Args:
            inputs: Batch data containing ground truth in inputs["smpl_params_w"]
            outputs: Model predictions with structure {"smplx": {...}, "camera": {...}}
            epoch: Current epoch number

        Returns:
            loss: Total weighted loss
            loss_dict: Dictionary with all individual loss components
        """

        # Compute loss (SMPLXHead output already in correct format for SMPLXLoss)
        outputs["smplx"]["transl"] = outputs["camera"]["transl_w"]

        # Add per-camera translations if available (e.g., from weak_perspective mode)
        if "transl_c" in outputs["camera"]:
            outputs["smplx"]["transl_cam"] = outputs["camera"]["transl_c"]

        # Add weak-perspective camera parameters if available
        if "weak_cam" in outputs["camera"]:
            outputs["smplx"]["weak_cam"] = outputs["camera"]["weak_cam"]

        loss, loss_dict = self.loss(
            preds=outputs["smplx"],
            targets=inputs["smpl_params_w"],
            Rt=inputs["extrinsics"],
            K=inputs["intrinsics"],
            mask=inputs.get("mask", None),
            bbx_xys=inputs.get("bbx_xys", None),
            scene_ptr=inputs.get("ptr"),
            epoch=epoch,
        )

        return loss, loss_dict

    def _convert_to_axis_angle(self, model_output: dict) -> dict:
        """Convert model predictions from 6D rotation to axis-angle format.

        Args:
            model_output: Model output with structure {"smplx": {...}, "camera": {...}}
                          where smplx contains 6D rotations

        Returns:
            Converted output with axis-angle rotations for SMPL-X model
        """
        from pytorch3d.transforms import matrix_to_axis_angle, rotation_6d_to_matrix

        # Create a copy to avoid modifying the original
        output_aa = {"smplx": {}, "camera": model_output["camera"]}
        smplx_preds = model_output["smplx"]

        for key, value in smplx_preds.items():
            # Skip per-camera orient tensors (only used by loss, not metrics)
            if key in ["global_orient_cam", "global_orient_w_per_cam"]:
                continue
            if key in ["global_orient", "body_pose", "pose"]:
                # Convert from 6D rotation to axis-angle
                if value.shape[-1] == 6:  # 6D rotation
                    # Convert: 6D -> rotation matrix -> axis-angle
                    rot_mat = rotation_6d_to_matrix(value)
                    value_aa = matrix_to_axis_angle(rot_mat)
                    output_aa["smplx"][key] = value_aa
                else:
                    # Already in axis-angle or different format
                    output_aa["smplx"][key] = value
            else:
                # Non-rotation parameters (betas, expression, etc.)
                output_aa["smplx"][key] = value

        # Handle full "pose" tensor - split into global_orient and body_pose
        if "pose" in output_aa["smplx"]:
            # pose: (P, L, 54, 3) in AA -> split into components
            full_pose = output_aa["smplx"]["pose"]
            output_aa["smplx"]["global_orient"] = full_pose[:, :, 0, :]  # (P, L, 3)
            output_aa["smplx"]["body_pose"] = full_pose[:, :, 1:, :].reshape(
                *full_pose.shape[:2], -1
            )  # (P, L, 53*3)
            del output_aa["smplx"]["pose"]

        return output_aa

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

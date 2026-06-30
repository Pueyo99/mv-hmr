"""Evaluate PVE-T-SC, jitter, and accel metrics on H36M and Harmony4D."""

import sys
import logging
import torch
from accelerate import Accelerator
from pytorch3d.transforms import rotation_6d_to_matrix, matrix_to_axis_angle
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from src.datasets import Harmony4DDataset, H36MDataset
from src.metrics import SMPLMetric
from src.models.mvhmr import MVHMR
from src.utils.bbx import compute_cliff_bbx
from src.utils.keypoints import normalize_kp2d
from src.utils.smplx_layer import SMPLXLayer

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

CHECKPOINT = "/home/g1jruiz/mv-hmr/outputs/detections_no-confidence/detections_no-confidence/checkpoints/best"

MODEL_CFG = dict(
    embedding_dim=512,
    decoder_layers=6,
    num_heads=8,
    mlp_ratio=4.0,
    dropout=0.1,
    imgfeat_dim=1024,
    decoder_type="mvv_scan",
    mamba_d_state=16,
    mamba_d_conv=4,
    ssm_ratio=2.0,
    camera_head_scale_factor=1.0,
    multi_person=False,
    kps_dim=17 * 2,  # checkpoint was trained without confidence (17*3); xy only
)

DATASETS = {
    "h36m": dict(
        cls=H36MDataset,
        kwargs=dict(root="/home/g1jruiz/h36m/", split="val", chunk_size=100, stride=100, chunking=False),
    ),
    "harmony4d": dict(
        cls=Harmony4DDataset,
        kwargs=dict(root="/home/g1jruiz/harmony4d/", split="val", chunk_size=100, stride=100, subsample_cameras=6, chunking=False),
    ),
}


def convert_to_axis_angle(model_output):
    output_aa = {"smplx": {}, "camera": model_output["camera"]}
    for key, value in model_output["smplx"].items():
        if key in ["global_orient_cam", "global_orient_w_per_cam"]:
            continue
        if key in ["global_orient", "body_pose", "pose"] and value.shape[-1] == 6:
            output_aa["smplx"][key] = matrix_to_axis_angle(rotation_6d_to_matrix(value))
        else:
            output_aa["smplx"][key] = value
    if "pose" in output_aa["smplx"]:
        fp = output_aa["smplx"].pop("pose")
        output_aa["smplx"]["global_orient"] = fp[:, :, 0, :]
        output_aa["smplx"]["body_pose"] = fp[:, :, 1:, :].reshape(*fp.shape[:2], -1)
    return output_aa


def eval_dataset(model, smplx, dataset_name, dataset_cls, dataset_kwargs, device):
    log.info(f"\n=== Evaluating {dataset_name} ===")
    ds = dataset_cls(**dataset_kwargs)
    loader = DataLoader(ds, batch_size=1, num_workers=4, shuffle=False, pin_memory=True)
    metrics = SMPLMetric(smplx).to(device)
    model.eval()

    with torch.no_grad():
        for batch in tqdm(loader, desc=dataset_name):
            # Move batch to device
            batch = batch.to(device)

            kps_2d = torch.cat(
                [batch["joints_2d"], torch.ones_like(batch["joints_2d"][..., 0:1])], dim=-1
            )
            keypoints = normalize_kp2d(kps_2d, batch["bbx_xys"])
            keypoints[~batch["mask"]] = 0
            cliffcam = compute_cliff_bbx(batch["bbx_xys"], batch["intrinsics"])

            model_output = model(
                keypoints=keypoints,
                cliffcam=cliffcam,
                imgfeat=batch["imgfeat"],
                E=batch["extrinsics"],
                K=batch["intrinsics"],
                img_size=batch["img_size"],
                bbx_xys=batch["bbx_xys"],
                mask=batch["mask"],
                ptr=batch.ptr,
            )

            model_output_aa = convert_to_axis_angle(model_output)

            metrics.update(
                model_output_aa,
                batch["smpl_params_w"],
                batch["mask"],
                batch.ptr,
                batch["extrinsics"],
            )

    result = metrics.compute()
    return result


def main():
    import torch.multiprocessing
    torch.multiprocessing.set_sharing_strategy("file_system")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    accelerator = Accelerator()

    log.info("Loading SMPL-X layer...")
    smplx = SMPLXLayer(model_path="/home/g1jruiz/mv-hmr/body_models/smplx").to(device)

    log.info("Building model...")
    model = MVHMR(**MODEL_CFG).to(device)
    model = accelerator.prepare(model)

    log.info(f"Loading checkpoint: {CHECKPOINT}")
    ckpt_path = f"{CHECKPOINT}/pytorch_model.bin"
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        log.warning(f"Missing keys ({len(missing)}): {missing[:5]}{'...' if len(missing)>5 else ''}")
    if unexpected:
        log.warning(f"Unexpected keys ({len(unexpected)}): {unexpected[:5]}")

    # This checkpoint uses kps_dim=34 (xy only). Monkeypatch encoder forward to strip conf dim
    # so that keypoints[..., :2] (34 features) are fed to kps_encoder instead of all 3.
    _orig_enc_fwd = model.encoder.forward

    def _patched_encoder_fwd(keypoints, cliffcam, imgfeat):
        import torch as _torch
        P, L, C, J, D = keypoints.shape
        # Use only x,y; zero out masking via confidence threshold
        visible_mask = keypoints[..., [2]] > 0.5
        keypoints = keypoints.clone()
        keypoints[~visible_mask[..., 0]] = 0
        kps_token = model.encoder.kps_encoder(keypoints[..., :2].reshape(P, L, C, -1))
        cliff_token = model.encoder.cliffcam_encoder(cliffcam)
        img_token = model.encoder.img_encoder(imgfeat)
        conf_score = keypoints[..., 2].mean(dim=-1)
        return kps_token + cliff_token, img_token, conf_score

    model.encoder.forward = _patched_encoder_fwd

    results = {}
    for name, cfg in DATASETS.items():
        results[name] = eval_dataset(model, smplx, name, cfg["cls"], cfg["kwargs"], device)

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    keys_to_report = ["accel", "jitter", "pve_t_sc"]
    for dataset_name, metrics in results.items():
        print(f"\n{dataset_name.upper()}")
        for k in keys_to_report:
            if k in metrics:
                print(f"  {k:15s}: {metrics[k].item():.2f} mm/s^n")
        print(f"  {'All metrics':}")
        for k, v in metrics.items():
            print(f"    {k:20s}: {v.item():.4f}")


if __name__ == "__main__":
    main()

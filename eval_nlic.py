from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from entropy_coding import prepare_real_coder_model, real_entropy_coding_forward
from models import NLIC


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
LAMBDA_BY_QUALITY = {
    1: 0.0025,
    2: 0.0035,
    3: 0.025,
    4: 0.05,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate NLIC on a directory of full-resolution images."
    )
    parser.add_argument("--dataset", type=Path, required=True, help="Image directory")
    parser.add_argument(
        "--quality",
        type=int,
        choices=range(1, 5),
        default=2,
        help="Rate point from 1 (lowest rate) to 4 (highest rate).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Optional checkpoint override. By default nlic_q{quality}.pth.tar is used.",
    )
    parser.add_argument(
        "--lambda-rd",
        type=float,
        help="Optional lambda override used only for the reported RD loss.",
    )
    parser.add_argument(
        "--rate-estimator",
        choices=("likelihood", "real"),
        default="likelihood",
        help="Use likelihood-based entropy estimation or real rANS entropy coding.",
    )
    parser.add_argument(
        "--real-scale-levels",
        type=int,
        default=1024,
        help="Gaussian scale table density used by real entropy coding.",
    )
    parser.add_argument(
        "--real-output",
        type=Path,
        default=Path(__file__).parent / "rec_and_bin",
        help="Output directory for real entropy coding bitstreams and reconstructions.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="PyTorch device, e.g. cuda, cuda:0, or cpu",
    )
    return parser.parse_args()


def load_model(checkpoint_path: Path, device: torch.device) -> NLIC:
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(state_dict, dict) or not state_dict:
        raise RuntimeError("The checkpoint must be a non-empty state dictionary")
    if not all(isinstance(key, str) and torch.is_tensor(value) for key, value in state_dict.items()):
        raise RuntimeError("The checkpoint contains data other than model parameters")
    hg_slim = any(".repeats." in key for key in state_dict)
    model = NLIC(hg_slim=hg_slim)
    incompatible = model.load_state_dict(state_dict, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Strict load failed: {incompatible}")
    model.to(device).eval()
    model.update(force=True)
    return model


def evaluate(
    model: NLIC,
    image_dir: Path,
    lmbda: float,
    device: torch.device,
    rate_estimator: str,
    real_scale_levels: int,
    real_output: Path,
) -> dict[str, float | int | str]:
    files = sorted(
        path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not files:
        raise RuntimeError(f"No supported images found in {image_dir}")

    y_bpp_total = 0.0
    z_bpp_total = 0.0
    bpp_total = 0.0
    psnr_total = 0.0
    total_bin_bytes = 0
    symbol_mismatches = 0

    if rate_estimator == "real":
        bin_dir = real_output / "bin"
        rec_dir = real_output / "rec"
        bin_dir.mkdir(parents=True, exist_ok=True)
        rec_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for path in files:
            with Image.open(path) as image:
                array = np.asarray(image.convert("RGB"), dtype=np.float32).copy()
            x = torch.from_numpy(array).unsqueeze(0).permute(0, 3, 1, 2).to(device) / 255.0
            _, _, height, width = x.shape

            padded_height = 256 * ((height - 1) // 256 + 1)
            padded_width = 256 * ((width - 1) // 256 + 1)
            padded = torch.zeros((1, 3, padded_height, padded_width), device=device)
            padded[:, :, :height, :width] = x

            pixels = height * width
            if rate_estimator == "likelihood":
                output = model(padded)
                reconstruction = output["x_hat"].clamp(0, 1)[:, :, :height, :width]
                y_bpp = torch.log(output["likelihoods"]["y"]).sum() / (
                    -math.log(2) * pixels
                )
                z_bpp = torch.log(output["likelihoods"]["z"]).sum() / (
                    -math.log(2) * pixels
                )
                y_bpp_value = y_bpp.item()
                z_bpp_value = z_bpp.item()
                bpp_value = y_bpp_value + z_bpp_value
            else:
                coded = real_entropy_coding_forward(model, padded, image_shape=(height, width))
                reconstruction = coded.x_hat.clamp(0, 1)[:, :, :height, :width]
                y_bpp_value = coded.y_bytes * 8.0 / pixels
                z_bpp_value = coded.z_bytes * 8.0 / pixels
                bin_path = bin_dir / f"{path.stem}.bin"
                rec_path = rec_dir / f"{path.stem}.png"
                bin_path.write_bytes(coded.bitstream)
                rec_array = (
                    reconstruction.squeeze(0)
                    .permute(1, 2, 0)
                    .mul(255.0)
                    .round()
                    .byte()
                    .cpu()
                    .numpy()
                )
                Image.fromarray(rec_array).save(rec_path)
                bin_bytes = bin_path.stat().st_size
                bpp_value = bin_bytes * 8.0 / pixels
                total_bin_bytes += bin_bytes
                symbol_mismatches += coded.symbol_mismatches
            mse = torch.mean((x - reconstruction).square())
            psnr = -10 * torch.log10(mse)

            y_bpp_total += y_bpp_value
            z_bpp_total += z_bpp_value
            bpp_total += bpp_value
            psnr_total += psnr.item()

    count = len(files)
    y_bpp = y_bpp_total / count
    z_bpp = z_bpp_total / count
    bpp = bpp_total / count
    psnr_mean = psnr_total / count
    metrics = {
        "images": count,
        "device": str(device),
        "lambda": lmbda,
        "bpp": bpp,
        "y_bpp": y_bpp,
        "z_bpp": z_bpp,
        "psnr": psnr_mean,
    }
    if rate_estimator == "real":
        metrics.update(
            {
                "beta_table": "center4",
                "real_output": str(real_output.resolve()),
                "total_bin_bytes": total_bin_bytes,
                "symbol_mismatches": symbol_mismatches,
            }
        )
    return metrics


def main() -> None:
    args = parse_args()
    torch.seed()
    torch.cuda.seed_all()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.checkpoint is None:
        args.checkpoint = (
            Path(__file__).parent
            / "nlic_models"
            / f"nlic_q{args.quality}.pth.tar"
        )
    if args.lambda_rd is None:
        args.lambda_rd = LAMBDA_BY_QUALITY[args.quality]
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if not args.dataset.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {args.dataset}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {args.checkpoint}")

    model = load_model(args.checkpoint, device)
    if args.rate_estimator == "real":
        prepare_real_coder_model(model, scale_levels=args.real_scale_levels)
    metrics = evaluate(
        model,
        args.dataset,
        args.lambda_rd,
        device,
        args.rate_estimator,
        args.real_scale_levels,
        args.real_output,
    )
    result = {
        "checkpoint": str(args.checkpoint.resolve()),
        "strict_load": True,
        **metrics,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

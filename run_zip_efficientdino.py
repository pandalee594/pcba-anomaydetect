#!/usr/bin/env python3
"""Run EfficientViT (EfficientDINO-style) gold/test patch compare on one zip.

Same postprocess / visualization as run_zip_anomalydino.py, but backbone is
timm EfficientViT-B1 (features_only). Results go to results_efficientdino/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import timm
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
ANOMALY_DINO = ROOT / "AnomalyDINO"
sys.path.insert(0, str(ANOMALY_DINO))

from src.post_eval import mean_top1p  # noqa: E402
from src.utils import dists2map  # noqa: E402

from run_zip_anomalydino import (  # noqa: E402
    build_defect_mask,
    extract_zip,
    find_zip_images,
    load_rgb,
    local_patch_distances,
    resize_to_match,
    save_result_image,
    strict_defect_pixels,
)

DEFAULT_WEIGHTS = ROOT / "dinov3_weight" / "efficientvit_b1_timm_features_only.pt"


class EfficientViTWrapper:
    """timm EfficientViT features_only backbone with AnomalyDINO-like API."""

    def __init__(
        self,
        device: str,
        smaller_edge_size: int = 672,
        weights: str | Path | None = None,
        model_name: str = "efficientvit_b1",
        feature_level: int = 2,
    ):
        self.device = device
        self.smaller_edge_size = smaller_edge_size
        self.model_name = model_name
        self.feature_level = feature_level
        self.weights_path = Path(weights) if weights else DEFAULT_WEIGHTS

        self.model = timm.create_model(model_name, pretrained=False, features_only=True)
        if not self.weights_path.is_file():
            raise FileNotFoundError(
                f"EfficientViT weights not found: {self.weights_path}"
            )
        ckpt = torch.load(self.weights_path, map_location="cpu", weights_only=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        missing, unexpected = self.model.load_state_dict(state, strict=True)
        if missing or unexpected:
            raise RuntimeError(
                f"Weight mismatch: missing={missing}, unexpected={unexpected}"
            )
        self.model.eval().to(device)

        # EfficientViT multi-scale strides: typically /4,/8,/16,/32
        self.stride = int(self.model.feature_info.reduction()[feature_level])
        self.channels = int(self.model.feature_info.channels()[feature_level])

        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    size=smaller_edge_size,
                    interpolation=transforms.InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )
        print(
            f"Loaded EfficientViT ({model_name}) from {self.weights_path}  "
            f"feature_level={feature_level} stride={self.stride} channels={self.channels}"
        )

    def prepare_image(self, img):
        if isinstance(img, str):
            img = Image.open(img).convert("RGB")
        elif isinstance(img, np.ndarray):
            img = Image.fromarray(img)

        image_tensor = self.transform(img)
        height, width = image_tensor.shape[1:]
        # Deepest stage needs multiple of 32; use that for all levels
        crop = 32
        cropped_h = height - height % crop
        cropped_w = width - width % crop
        image_tensor = image_tensor[:, :cropped_h, :cropped_w]
        grid_size = (cropped_h // self.stride, cropped_w // self.stride)
        return image_tensor, grid_size

    def extract_features(self, image_tensor: torch.Tensor) -> np.ndarray:
        with torch.inference_mode():
            batch = image_tensor.unsqueeze(0).to(self.device)
            outs = self.model(batch)
            feat = outs[self.feature_level]  # B,C,H,W
            # -> (H*W, C) to match DINOv2/v3 patch tokens
            tokens = feat.permute(0, 2, 3, 1).reshape(-1, feat.shape[1])
        return tokens.float().cpu().numpy()


def score_image(image_test, image_ref, model, local_radius: int = 1):
    image_test = resize_to_match(image_test, image_ref)
    ref_tensor, grid_size = model.prepare_image(image_ref)
    test_tensor, test_grid = model.prepare_image(image_test)
    features_ref = model.extract_features(ref_tensor)
    features_test = model.extract_features(test_tensor)

    if grid_size != test_grid:
        raise RuntimeError(
            f"Gold/test patch grids differ: gold={grid_size}, test={test_grid}."
        )
    if features_ref.shape[0] != grid_size[0] * grid_size[1]:
        raise RuntimeError(
            f"Feature count mismatch: {features_ref.shape[0]} vs grid {grid_size}"
        )

    distances = local_patch_distances(
        features_ref, features_test, grid_size, radius=local_radius
    )
    patch_map = distances.reshape(grid_size)
    anomaly_score = float(mean_top1p(distances))
    return anomaly_score, patch_map, grid_size, image_test


def main():
    parser = argparse.ArgumentParser(
        description="Run EfficientViT patch compare on one zip (gold vs test)."
    )
    parser.add_argument("zip_path", type=Path, help="Path to input zip")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=ROOT / "results_efficientdino",
        help="Directory to save outputs (default: results_efficientdino)",
    )
    parser.add_argument(
        "--model",
        default="efficientvit_b1",
        help="timm EfficientViT model name (default: efficientvit_b1)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=f"Path to .pt weights (default: {DEFAULT_WEIGHTS})",
    )
    parser.add_argument(
        "--feature-level",
        type=int,
        default=2,
        choices=[0, 1, 2, 3],
        help="Which multi-scale feature map to use (0 finest /4, 2=/16, 3=/32; default: 2)",
    )
    parser.add_argument(
        "--edge-size",
        type=int,
        default=672,
        help="Resize shorter edge before inference (default: 672)",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Inference device",
    )
    parser.add_argument(
        "--local-radius",
        type=int,
        default=1,
        help="Search gold patches in (2r+1)x(2r+1) neighborhood (default: 1)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Distance threshold for defect boxes (default: 0.3)",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=100,
        help="Ignore connected blobs smaller than this many pixels",
    )
    parser.add_argument(
        "--dilate",
        type=int,
        default=0,
        help="Dilate thresholded mask by this many pixels (default: 0)",
    )
    parser.add_argument(
        "--keep-extract",
        action="store_true",
        help="Keep extracted zip contents",
    )
    args = parser.parse_args()

    zip_path = args.zip_path.resolve()
    if not zip_path.is_file():
        raise SystemExit(f"Zip not found: {zip_path}")

    sample_name = zip_path.stem
    out_dir = args.output_dir.resolve() / sample_name
    out_dir.mkdir(parents=True, exist_ok=True)

    tmp_root = Path(tempfile.mkdtemp(prefix="efficientdino_"))
    try:
        extract_dir = extract_zip(zip_path, tmp_root)
        gold_paths, test_path = find_zip_images(extract_dir)

        image_ref = load_rgb(gold_paths[0])
        image_test = load_rgb(test_path)

        print(f"Gold: {gold_paths[0].name} (+{len(gold_paths)-1} more ignored by EfficientViT path)")
        print(f"Test: {test_path.name}")
        print(f"Gold shape: {image_ref.shape}, Test shape: {image_test.shape}")

        model = EfficientViTWrapper(
            device=args.device,
            smaller_edge_size=args.edge_size,
            weights=args.weights,
            model_name=args.model,
            feature_level=args.feature_level,
        )
        score, patch_map, grid_size, image_scored = score_image(
            image_test,
            image_ref,
            model,
            local_radius=args.local_radius,
        )

        result_img_path = out_dir / "result.png"
        meta_path = out_dir / "result.json"

        full_map = dists2map(patch_map, image_scored.shape)
        defect_mask, regions = build_defect_mask(
            full_map,
            threshold=args.threshold,
            min_area=args.min_area,
            dilate_px=args.dilate,
        )
        strict_mask = strict_defect_pixels(full_map, args.threshold)

        mask_path = out_dir / "mask.png"
        cv2.imwrite(str(mask_path), (defect_mask.astype(np.uint8) * 255))

        save_result_image(
            image_ref,
            image_scored,
            defect_mask,
            threshold=args.threshold,
            anomaly_score=score,
            local_radius=args.local_radius,
            out_path=result_img_path,
            regions=regions,
            draw_boxes=False,
        )

        meta = {
            "zip_path": str(zip_path),
            "gold_file": gold_paths[0].name,
            "test_file": test_path.name,
            "output_type": "segmentation_mask",
            "anomaly_score": score,
            "threshold": args.threshold,
            "heat_max": float(full_map.max()),
            "heat_p99": float(np.percentile(full_map, 99)),
            "mask_area_px": int(defect_mask.sum()),
            "defect_count": len(regions),
            "defect_area_px": int(strict_mask.sum()),
            "defect_regions": regions,
            "backbone": "efficientvit",
            "model": args.model,
            "weights_source": str(Path(args.weights).resolve()),
            "feature_level": args.feature_level,
            "stride": model.stride,
            "channels": model.channels,
            "edge_size": args.edge_size,
            "grid_size": list(grid_size),
            "local_radius": args.local_radius,
            "match_mode": "local" if args.local_radius > 0 else "same_position",
            "dilate": args.dilate,
            "outputs": {
                "result_image": str(result_img_path),
                "mask_png": str(mask_path),
            },
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"\nAnomaly score: {score:.4f}")
        if args.local_radius > 0:
            win = 2 * args.local_radius + 1
            print(
                f"Mode: local patch compare, radius={args.local_radius} "
                f"({win}x{win} gold neighbors)"
            )
        else:
            print("Mode: same-position patch compare")
        print(
            f"Seg mask: thr={args.threshold} → {int(defect_mask.sum())} px, "
            f"{len(regions)} instance(s)"
        )
        print(f"Grid: {list(grid_size)}  heat_max={full_map.max():.3f}  heat_p99={np.percentile(full_map, 99):.3f}")
        print(f"Results saved to: {out_dir}")
        print("  mask.png:    binary segmentation mask (primary)")
        print("  result.png:  gold | test+mask overlay")
        print("  result.json: scores and optional instance metadata")
    finally:
        if args.keep_extract:
            kept = out_dir / "extracted"
            if kept.exists():
                shutil.rmtree(kept)
            shutil.copytree(tmp_root, kept)
            print(f"Extracted files kept at: {kept}")
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()

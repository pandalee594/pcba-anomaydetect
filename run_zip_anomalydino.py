#!/usr/bin/env python3
"""Run AnomalyDINO on a single zip (tempImages=gold, image=test)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

# AnomalyDINO lives next to this script
ROOT = Path(__file__).resolve().parent
ANOMALY_DINO = ROOT / "AnomalyDINO"
sys.path.insert(0, str(ANOMALY_DINO))

from src.backbones import get_model, resolve_dinov3_model_id  # noqa: E402
from src.post_eval import mean_top1p  # noqa: E402
from src.utils import dists2map  # noqa: E402

DINOV2_LOCAL = ANOMALY_DINO / "dinov2"


def load_model(model_name: str, device: str, edge_size: int, weights: str | None = None):
    """Load backbone; prefer local dinov2/dinov3 clones when available."""
    if DINOV2_LOCAL.is_dir() and model_name.startswith("dinov2"):
        import torch
        from torchvision import transforms

        from src.backbones import DINOv2Wrapper

        wrapper = DINOv2Wrapper.__new__(DINOv2Wrapper)
        wrapper.device = device
        wrapper.smaller_edge_size = edge_size
        wrapper.half_precision = False
        wrapper.model_name = model_name
        wrapper.model = torch.hub.load(str(DINOV2_LOCAL), model_name, source="local")
        wrapper.model.eval()
        wrapper.transform = transforms.Compose(
            [
                transforms.Resize(
                    size=edge_size,
                    interpolation=transforms.InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                ),
            ]
        )
        wrapper.model = wrapper.model.to(device)
        print(f"Loaded DINOv2 from local repo: {DINOV2_LOCAL}")
        return wrapper

    return get_model(model_name, device, smaller_edge_size=edge_size, weights=weights)


def model_metadata(model, model_name: str) -> dict:
    if model_name.startswith("dinov3") or model_name.startswith("facebook/dinov3"):
        hf_id = getattr(model, "hf_model_id", resolve_dinov3_model_id(model_name))
        meta = {"backbone": "dinov3", "model": model_name, "hf_model_id": hf_id}
        if hasattr(model, "weights_source"):
            meta["weights_source"] = model.weights_source
        if hasattr(model, "hub_name"):
            meta["hub_name"] = model.hub_name
        return meta
    if model_name.startswith("dinov2"):
        return {"backbone": "dinov2", "model": model_name}
    return {"backbone": "other", "model": model_name}


def find_zip_images(extract_dir: Path) -> tuple[Path, Path]:
    gold_candidates = sorted(extract_dir.glob("**/tempImages@*.png"))
    test_candidates = sorted(extract_dir.glob("**/image@*.png"))

    if not gold_candidates:
        raise FileNotFoundError(f"No tempImages@*.png found in {extract_dir}")
    if not test_candidates:
        raise FileNotFoundError(f"No image@*.png found in {extract_dir}")

    return gold_candidates[0], test_candidates[0]


def extract_zip(zip_path: Path, work_dir: Path) -> Path:
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(work_dir)
    # zip usually contains one top-level folder
    children = [p for p in work_dir.iterdir() if p.is_dir()]
    return children[0] if len(children) == 1 else work_dir


def load_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def same_position_patch_distances(
    features_ref: np.ndarray,
    features_test: np.ndarray,
) -> np.ndarray:
    """Cosine distance between gold/test features at the same patch index."""
    ref = features_ref.astype(np.float32)
    test = features_test.astype(np.float32)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True) + 1e-8
    test /= np.linalg.norm(test, axis=1, keepdims=True) + 1e-8
    return (1.0 - np.sum(ref * test, axis=1)).astype(np.float32)


def local_patch_distances(
    features_ref: np.ndarray,
    features_test: np.ndarray,
    grid_size: tuple[int, int],
    radius: int,
) -> np.ndarray:
    """Min cosine distance to gold patches in a (2r+1)^2 neighborhood."""
    if radius <= 0:
        return same_position_patch_distances(features_ref, features_test)

    gh, gw = grid_size
    n = gh * gw
    ref = features_ref.astype(np.float32)
    test = features_test.astype(np.float32)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True) + 1e-8
    test /= np.linalg.norm(test, axis=1, keepdims=True) + 1e-8
    ref_grid = ref.reshape(gh, gw, -1)

    pad = radius
    ref_padded = np.pad(ref_grid, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    win = 2 * radius + 1

    distances = np.zeros(n, dtype=np.float32)
    for i in range(gh):
        for j in range(gw):
            neighbors = ref_padded[i : i + win, j : j + win, :].reshape(-1, ref.shape[1])
            distances[i * gw + j] = 1.0 - float(np.max(neighbors @ test[i * gw + j]))

    return distances


def resize_to_match(image: np.ndarray, ref: np.ndarray) -> np.ndarray:
    if image.shape[:2] == ref.shape[:2]:
        return image
    return cv2.resize(
        image,
        (ref.shape[1], ref.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )


def score_image(
    image_test: np.ndarray,
    image_ref: np.ndarray,
    model,
    local_radius: int = 1,
):
    """Compare test vs gold; local_radius=1 searches 3x3 gold neighbors per patch."""
    image_test = resize_to_match(image_test, image_ref)

    ref_tensor, grid_size = model.prepare_image(image_ref)
    test_tensor, test_grid = model.prepare_image(image_test)
    features_ref = model.extract_features(ref_tensor)
    features_test = model.extract_features(test_tensor)

    if grid_size != test_grid:
        raise RuntimeError(
            f"Gold/test patch grids differ: gold={grid_size}, test={test_grid}. "
            "Check input aspect ratios."
        )

    distances = local_patch_distances(
        features_ref, features_test, grid_size, radius=local_radius
    )
    patch_map = distances.reshape(grid_size)
    anomaly_score = float(mean_top1p(distances))
    return anomaly_score, patch_map, grid_size, image_test


def upsample_heat_map(patch_map: np.ndarray, image_shape: tuple[int, int, int]) -> np.ndarray:
    """Upscale patch distances to full image resolution and smooth."""
    return dists2map(patch_map, image_shape)


def build_defect_mask(
    heat_map: np.ndarray,
    threshold: float,
    min_area: int = 100,
    dilate_px: int = 15,
) -> tuple[np.ndarray, list[dict]]:
    """Threshold heat map; return binary mask and defect region metadata."""
    raw_mask = (heat_map >= threshold).astype(np.uint8)

    if dilate_px > 0:
        dilate_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilate_px, dilate_px)
        )
        raw_mask = cv2.dilate(raw_mask, dilate_kernel)

    # Remove tiny speckles, fill small holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    regions: list[dict] = []

    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        cleaned[labels == label_id] = 1
        regions.append(
            {
                "id": len(regions) + 1,
                "bbox_xywh": [x, y, w, h],
                "area_px": area,
                "max_score": float(heat_map[labels == label_id].max()),
                "mean_score": float(heat_map[labels == label_id].mean()),
            }
        )

    regions.sort(key=lambda r: r["max_score"], reverse=True)
    for i, region in enumerate(regions, start=1):
        region["id"] = i

    return cleaned.astype(bool), regions


def strict_defect_pixels(heat_map: np.ndarray, threshold: float) -> np.ndarray:
    """Pixels strictly above threshold (not dilated)."""
    return heat_map >= threshold


def draw_defect_boxes(
    image: np.ndarray,
    regions: list[dict],
    threshold: float,
) -> np.ndarray:
    """Draw bbox + score labels on a copy of the image."""
    marked = image.copy()
    h, w = marked.shape[:2]
    box_color = (255, 40, 40)
    for region in regions:
        x, y, bw, bh = region["bbox_xywh"]
        thickness = max(4, min(w, h) // 500)
        cv2.rectangle(marked, (x, y), (x + bw, y + bh), box_color, thickness=thickness)
        label = f"#{region['id']} {region['max_score']:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(1.0, min(w, h) / 2200)
        text_th = max(2, int(scale * 2))
        (tw, th), baseline = cv2.getTextSize(label, font, scale, text_th)
        ty = max(y - 10, th + 10)
        cv2.rectangle(
            marked, (x, ty - th - 8), (x + tw + 12, ty + baseline), (0, 0, 0), -1
        )
        cv2.putText(
            marked, label, (x + 6, ty), font, scale, (255, 255, 0), text_th, cv2.LINE_AA
        )

    if not regions:
        cv2.putText(
            marked,
            f"No defect >= threshold {threshold:.2f}",
            (40, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.0,
            (255, 80, 80),
            4,
            cv2.LINE_AA,
        )
    return marked


def save_result_image(
    image_gold: np.ndarray,
    image_test: np.ndarray,
    regions: list[dict],
    threshold: float,
    anomaly_score: float,
    local_radius: int,
    out_path: Path,
    panel_h: int = 1200,
) -> Path:
    """Save one stitched image: gold (left) | test with defect boxes (right)."""
    if image_gold.shape[:2] != image_test.shape[:2]:
        image_gold = cv2.resize(
            image_gold,
            (image_test.shape[1], image_test.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    marked = draw_defect_boxes(image_test, regions, threshold)
    h, w = image_test.shape[:2]
    panel_w = int(panel_h * w / h)
    gold_small = cv2.resize(image_gold, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    marked_small = cv2.resize(marked, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    # column labels
    label_h = 48
    for img, title in ((gold_small, "Gold"), (marked_small, "Test + defects")):
        cv2.putText(
            img,
            title,
            (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )

    gap = np.ones((panel_h, 12, 3), dtype=np.uint8) * 32
    body = np.concatenate([gold_small, gap, marked_small], axis=1)

    title_bar = np.ones((64, body.shape[1], 3), dtype=np.uint8) * 255
    if local_radius > 0:
        win = 2 * local_radius + 1
        mode = f"local r={local_radius} ({win}x{win})"
    else:
        mode = "same-position"
    caption = (
        f"score={anomaly_score:.3f}  threshold={threshold:.2f}  "
        f"defects={len(regions)}  {mode}"
    )
    cv2.putText(
        title_bar,
        caption,
        (16, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    panel = np.concatenate([title_bar, body], axis=0)
    cv2.imwrite(str(out_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Run AnomalyDINO on one zip (tempImages=gold, image=test)."
    )
    parser.add_argument("zip_path", type=Path, help="Path to input zip")
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=ROOT / "results_anomalydino",
        help="Directory to save outputs",
    )
    parser.add_argument(
        "--model",
        default="dinov3-vits16",
        help="Backbone model (default: dinov3-vits16; also dinov2_vits14 for A/B)",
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
        help="Search gold patches in (2r+1)x(2r+1) neighborhood (default: 1 -> 3x3)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Distance threshold: below = normal (0), above = defect (default: 0.4)",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=100,
        help="Ignore connected defect blobs smaller than this many pixels (default: 100)",
    )
    parser.add_argument(
        "--dilate",
        type=int,
        default=15,
        help="Dilate thresholded mask by this many pixels to merge nearby defects (default: 15)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Path to DINOv3 .pth weights (or set DINOV3_WEIGHTS env)",
    )
    parser.add_argument(
        "--keep-extract",
        action="store_true",
        help="Keep extracted zip contents (for debugging)",
    )
    args = parser.parse_args()

    zip_path = args.zip_path.resolve()
    if not zip_path.is_file():
        raise SystemExit(f"Zip not found: {zip_path}")

    sample_name = zip_path.stem
    out_dir = args.output_dir.resolve() / sample_name
    out_dir.mkdir(parents=True, exist_ok=True)

    tmp_root = Path(tempfile.mkdtemp(prefix="anomalydino_"))
    try:
        extract_dir = extract_zip(zip_path, tmp_root)
        gold_path, test_path = find_zip_images(extract_dir)

        image_ref = load_rgb(gold_path)
        image_test = load_rgb(test_path)

        print(f"Gold: {gold_path.name}")
        print(f"Test: {test_path.name}")
        print(f"Gold shape: {image_ref.shape}, Test shape: {image_test.shape}")

        model = load_model(args.model, args.device, args.edge_size, weights=args.weights)
        score, patch_map, grid_size, image_scored = score_image(
            image_test,
            image_ref,
            model,
            local_radius=args.local_radius,
        )

        result_img_path = out_dir / "result.png"
        meta_path = out_dir / "result.json"

        full_map = upsample_heat_map(patch_map, image_scored.shape)

        defect_mask, regions = build_defect_mask(
            full_map,
            threshold=args.threshold,
            min_area=args.min_area,
            dilate_px=args.dilate,
        )
        strict_mask = strict_defect_pixels(full_map, args.threshold)

        save_result_image(
            image_ref,
            image_scored,
            regions,
            threshold=args.threshold,
            anomaly_score=score,
            local_radius=args.local_radius,
            out_path=result_img_path,
        )

        meta = {
            "zip_path": str(zip_path),
            "gold_file": gold_path.name,
            "test_file": test_path.name,
            "anomaly_score": score,
            "threshold": args.threshold,
            "heat_max": float(full_map.max()),
            "heat_p99": float(np.percentile(full_map, 99)),
            "defect_count": len(regions),
            "defect_area_px": int(strict_mask.sum()),
            "defect_regions": regions,
            **model_metadata(model, args.model),
            "edge_size": args.edge_size,
            "grid_size": list(grid_size),
            "local_radius": args.local_radius,
            "match_mode": "local" if args.local_radius > 0 else "same_position",
            "outputs": {
                "result_image": str(result_img_path),
            },
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"\nAnomaly score: {score:.4f}")
        if args.local_radius > 0:
            win = 2 * args.local_radius + 1
            print(f"Mode: local patch compare, radius={args.local_radius} ({win}x{win} gold neighbors)")
        else:
            print("Mode: same-position patch compare")
        print(f"Threshold: {args.threshold}  ->  {len(regions)} defect region(s), {strict_mask.sum()} px (strict)")
        print(f"Results saved to: {out_dir}")
        print(f"  result.png:  gold | test+boxes")
        print(f"  result.json: scores and bbox metadata")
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

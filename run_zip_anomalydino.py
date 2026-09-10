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


def load_model(
    model_name: str,
    device: str,
    edge_size: int,
    weights: str | None = None,
    n_last_layers: int = 1,
):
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
        wrapper.n_last_layers = max(1, int(n_last_layers))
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

    return get_model(
        model_name,
        device,
        smaller_edge_size=edge_size,
        weights=weights,
        n_last_layers=n_last_layers,
    )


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


def find_zip_images(extract_dir: Path) -> tuple[list[Path], Path]:
    """Return all gold templates (tempImages@*) and the first test image (image@*)."""
    gold_candidates = sorted(extract_dir.glob("**/tempImages@*.png"))
    test_candidates = sorted(extract_dir.glob("**/image@*.png"))

    if not gold_candidates:
        raise FileNotFoundError(f"No tempImages@*.png found in {extract_dir}")
    if not test_candidates:
        raise FileNotFoundError(f"No image@*.png found in {extract_dir}")

    return gold_candidates, test_candidates[0]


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


def multi_local_patch_distances(
    features_refs: list[np.ndarray],
    features_test: np.ndarray,
    grid_size: tuple[int, int],
    radius: int,
) -> np.ndarray:
    """Min distance over all templates × local neighborhoods (closest match wins)."""
    if not features_refs:
        raise ValueError("features_refs must be non-empty")
    dists = local_patch_distances(features_refs[0], features_test, grid_size, radius)
    for fr in features_refs[1:]:
        dists = np.minimum(
            dists, local_patch_distances(fr, features_test, grid_size, radius)
        )
    return dists


def resize_to_match(image: np.ndarray, ref: np.ndarray) -> np.ndarray:
    if image.shape[:2] == ref.shape[:2]:
        return image
    return cv2.resize(
        image,
        (ref.shape[1], ref.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )


def extract_ref_features(image_ref: np.ndarray, model):
    """Prepare gold image and extract patch features (for caching across tests)."""
    ref_tensor, grid_size = model.prepare_image(image_ref)
    features_ref = model.extract_features(ref_tensor)
    return features_ref, grid_size


def score_image(
    image_test: np.ndarray,
    image_ref: np.ndarray | list[np.ndarray],
    model,
    local_radius: int = 1,
    features_ref: np.ndarray | None = None,
    ref_grid_size: tuple[int, int] | None = None,
    features_refs: list[np.ndarray] | None = None,
):
    """Compare test vs one or more golds; local_radius=1 → 3x3 neighbors per gold.

    Multi-template: for each test patch, take min distance across all golds'
    local neighborhoods (N templates × (2r+1)^2 candidates).

    Pass ``features_refs`` (or single ``features_ref``) to skip gold re-extraction.
    """
    if isinstance(image_ref, (list, tuple)):
        if not image_ref:
            raise ValueError("image_ref list must be non-empty")
        image_refs = list(image_ref)
    else:
        image_refs = [image_ref]

    primary = image_refs[0]
    image_refs = [primary] + [resize_to_match(g, primary) for g in image_refs[1:]]
    image_test = resize_to_match(image_test, primary)

    if features_refs is None:
        if features_ref is not None:
            if ref_grid_size is None:
                raise ValueError("ref_grid_size is required when features_ref is provided")
            features_refs = [features_ref]
            grid_size = ref_grid_size
        else:
            features_refs = []
            grid_size = None
            for g in image_refs:
                feat, gs = extract_ref_features(g, model)
                if grid_size is None:
                    grid_size = gs
                elif gs != grid_size:
                    raise RuntimeError(
                        f"Gold patch grids differ across templates: {grid_size} vs {gs}"
                    )
                features_refs.append(feat)
    else:
        if not features_refs:
            raise ValueError("features_refs must be non-empty")
        if ref_grid_size is None:
            raise ValueError("ref_grid_size is required when features_refs is provided")
        grid_size = ref_grid_size

    test_tensor, test_grid = model.prepare_image(image_test)
    features_test = model.extract_features(test_tensor)

    if grid_size != test_grid:
        raise RuntimeError(
            f"Gold/test patch grids differ: gold={grid_size}, test={test_grid}. "
            "Check input aspect ratios."
        )

    distances = multi_local_patch_distances(
        features_refs, features_test, grid_size, radius=local_radius
    )
    patch_map = distances.reshape(grid_size)
    anomaly_score = float(mean_top1p(distances))
    return anomaly_score, patch_map, grid_size, image_test


def upsample_heat_map(patch_map: np.ndarray, image_shape: tuple[int, int, int]) -> np.ndarray:
    """Upscale patch distances to full image resolution and smooth."""
    return dists2map(patch_map, image_shape)


def anomaly_seg_head(
    patch_map: np.ndarray,
    image_shape: tuple[int, ...],
    threshold: float,
    *,
    min_area: int = 100,
    morph_px: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Dense segmentation head: patch anomaly → soft map → binary mask.

    This is the primary output path (mask). Bounding boxes are optional metadata
    derived from connected components on the mask — not the main representation.

    Returns:
        soft_map: float HxW anomaly scores (upsampled)
        binary_mask: bool HxW
        regions: optional instance list (bbox etc.) for debugging / legacy UI
    """
    soft_map = upsample_heat_map(patch_map, image_shape)
    binary = (soft_map >= threshold).astype(np.uint8)

    if morph_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_px, morph_px))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)

    # Instance metadata (optional); filter tiny blobs
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary)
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
                "max_score": float(soft_map[labels == label_id].max()),
                "mean_score": float(soft_map[labels == label_id].mean()),
            }
        )
    regions.sort(key=lambda r: r["max_score"], reverse=True)
    for i, region in enumerate(regions, start=1):
        region["id"] = i

    if regions:
        binary_mask = cleaned.astype(bool)
    else:
        binary_mask = binary.astype(bool)

    return soft_map.astype(np.float32), binary_mask, regions


def build_defect_mask(
    heat_map: np.ndarray,
    threshold: float,
    min_area: int = 100,
    dilate_px: int = 0,
) -> tuple[np.ndarray, list[dict]]:
    """Legacy wrapper: threshold a full-res heat map → mask + optional regions.

    Prefer ``anomaly_seg_head`` (patch_map → mask) for new code.
    ``dilate_px`` kept for CLI compat; mapped to a light morph if > 0.
    """
    morph = 7 if dilate_px > 0 else 0
    raw = (heat_map >= threshold).astype(np.uint8)
    if dilate_px > 0:
        dilate_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (dilate_px, dilate_px)
        )
        raw = cv2.dilate(raw, dilate_kernel)
    if morph > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph, morph))
        raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    cleaned = np.zeros_like(raw)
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


def overlay_seg_mask(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    color: tuple[int, int, int] = (255, 48, 48),
    alpha: float = 0.45,
) -> np.ndarray:
    """Alpha-blend binary segmentation mask onto RGB image."""
    out = image.copy()
    m = mask.astype(bool)
    if not np.any(m):
        return out
    tint = np.zeros_like(out)
    tint[m] = color
    out[m] = (
        (1.0 - alpha) * out[m].astype(np.float32) + alpha * tint[m].astype(np.float32)
    ).astype(np.uint8)
    # crisp contour
    contours, _ = cv2.findContours(
        m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    thickness = max(2, min(out.shape[0], out.shape[1]) // 600)
    cv2.drawContours(out, contours, -1, color, thickness)
    return out


def draw_defect_boxes(
    image: np.ndarray,
    regions: list[dict],
    threshold: float,
) -> np.ndarray:
    """Optional: draw bbox + score labels (legacy / debug)."""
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
    mask: np.ndarray,
    threshold: float,
    anomaly_score: float,
    local_radius: int,
    out_path: Path,
    panel_h: int = 1200,
    regions: list[dict] | None = None,
    draw_boxes: bool = False,
) -> Path:
    """Save gold | test+segmentation-mask panel (boxes optional)."""
    if image_gold.shape[:2] != image_test.shape[:2]:
        image_gold = cv2.resize(
            image_gold,
            (image_test.shape[1], image_test.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    marked = overlay_seg_mask(image_test, mask)
    if draw_boxes and regions:
        marked = draw_defect_boxes(marked, regions, threshold)

    h, w = image_test.shape[:2]
    panel_w = int(panel_h * w / h)
    gold_small = cv2.resize(image_gold, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    marked_small = cv2.resize(marked, (panel_w, panel_h), interpolation=cv2.INTER_AREA)

    for img, title in ((gold_small, "Gold"), (marked_small, "Test + seg mask")):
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
    mask_ratio = float(mask.mean()) if mask.size else 0.0
    caption = (
        f"score={anomaly_score:.3f}  thr={threshold:.2f}  "
        f"mask={mask_ratio * 100:.2f}%  {mode}"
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
        "--feature-layers",
        type=int,
        default=1,
        help="Use last N ViT blocks as features (1=top only; 4=mid-high concat experiment)",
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
        default=0,
        help="Optional dilate on thresholded mask before morph (default: 0; mask-first path)",
    )
    parser.add_argument(
        "--draw-boxes",
        action="store_true",
        help="Also draw optional bboxes on result.png (mask remains primary)",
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
        gold_paths, test_path = find_zip_images(extract_dir)

        image_refs = [load_rgb(p) for p in gold_paths]
        image_test = load_rgb(test_path)
        image_ref = image_refs[0]

        print(f"Golds ({len(gold_paths)}): {[p.name for p in gold_paths]}")
        print(f"Test: {test_path.name}")
        print(f"Gold shape: {image_ref.shape}, Test shape: {image_test.shape}")

        model = load_model(
            args.model,
            args.device,
            args.edge_size,
            weights=args.weights,
            n_last_layers=args.feature_layers,
        )
        score, patch_map, grid_size, image_scored = score_image(
            image_test,
            image_refs,
            model,
            local_radius=args.local_radius,
        )

        result_img_path = out_dir / "result.png"
        mask_path = out_dir / "mask.png"
        soft_path = out_dir / "soft_map.png"
        meta_path = out_dir / "result.json"

        # Optional legacy dilate on top of seg head (usually leave 0)
        soft_map, defect_mask, regions = anomaly_seg_head(
            patch_map,
            image_scored.shape,
            threshold=args.threshold,
            min_area=args.min_area,
            morph_px=0,
        )
        if args.dilate > 0:
            defect_mask, regions = build_defect_mask(
                soft_map,
                threshold=args.threshold,
                min_area=args.min_area,
                dilate_px=args.dilate,
            )

        mask_u8 = (defect_mask.astype(np.uint8) * 255)
        cv2.imwrite(str(mask_path), mask_u8)

        # Soft map visualization (normalized gray / turbo-ish via applyColorMap)
        soft_norm = soft_map - soft_map.min()
        denom = float(soft_norm.max()) + 1e-8
        soft_u8 = (soft_norm / denom * 255.0).astype(np.uint8)
        soft_color = cv2.applyColorMap(soft_u8, cv2.COLORMAP_INFERNO)
        cv2.imwrite(str(soft_path), soft_color)

        save_result_image(
            image_ref,
            image_scored,
            defect_mask,
            threshold=args.threshold,
            anomaly_score=score,
            local_radius=args.local_radius,
            out_path=result_img_path,
            regions=regions,
            draw_boxes=args.draw_boxes,
        )

        mask_area = int(defect_mask.sum())
        mask_ratio = float(defect_mask.mean()) if defect_mask.size else 0.0
        meta = {
            "zip_path": str(zip_path),
            "gold_file": gold_paths[0].name,
            "gold_files": [p.name for p in gold_paths],
            "num_templates": len(gold_paths),
            "test_file": test_path.name,
            "output_type": "segmentation_mask",
            "anomaly_score": score,
            "threshold": args.threshold,
            "heat_max": float(soft_map.max()),
            "heat_p99": float(np.percentile(soft_map, 99)),
            "mask_area_px": mask_area,
            "mask_area_ratio": mask_ratio,
            "instance_count": len(regions),
            "defect_regions": regions,
            **model_metadata(model, args.model),
            "edge_size": args.edge_size,
            "feature_layers": args.feature_layers,
            "grid_size": list(grid_size),
            "local_radius": args.local_radius,
            "match_mode": "local" if args.local_radius > 0 else "same_position",
            "outputs": {
                "result_image": str(result_img_path),
                "mask_png": str(mask_path),
                "soft_map_png": str(soft_path),
            },
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"\nAnomaly score: {score:.4f}")
        if args.local_radius > 0:
            win = 2 * args.local_radius + 1
            print(f"Mode: local patch compare, radius={args.local_radius} ({win}x{win} gold neighbors)")
        else:
            print("Mode: same-position patch compare")
        print(
            f"Seg head: thr={args.threshold} → mask {mask_area} px "
            f"({mask_ratio * 100:.2f}%), {len(regions)} instance(s)"
        )
        print(f"Results saved to: {out_dir}")
        print(f"  mask.png:     binary segmentation mask (primary)")
        print(f"  soft_map.png: anomaly soft map")
        print(f"  result.png:   gold | test+mask overlay")
        print(f"  result.json:  scores + optional instance metadata")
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

#!/usr/bin/env python3
"""Run AnomalyDINO on a single zip (tempImages=gold, image=test)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
import zipfile
from collections import OrderedDict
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


# Score-head mapping over raw cosine distance d = 1 - cos.
# fixed (default): s = clip(d / d_hi, 0, 1); d_hi from gold self-calibration when enabled.
DEFAULT_SCORE_MODE = "fixed"
DEFAULT_SCORE_D_HI = 0.2  # fallback when calibration unavailable
DEFAULT_SCORE_D_LO = 0.0
DEFAULT_SCORE_CALIBRATE = True
DEFAULT_CALIB_PERCENTILE = 99.0
DEFAULT_CALIB_D_HI_MIN = 0.05
DEFAULT_CALIB_D_HI_MAX = 0.5
# relative (experimental): image-wise MAD z → linear soft map
DEFAULT_SCORE_Z_CAP = 6.0
DEFAULT_SCORE_Z0 = 0.0
DEFAULT_SCORE_TAU = DEFAULT_SCORE_Z_CAP
DEFAULT_SCORE_TRIM_TOP_PCT = 1.0
DEFAULT_SCORE_MIN_SCALE = 0.01
DEFAULT_THRESHOLD_FIXED = 0.5
DEFAULT_THRESHOLD_RELATIVE = 0.5
DEFAULT_THRESHOLD_RAW = 0.4


def _inference_shift_to_orig_px(image: np.ndarray, shift_infer_px: int, edge_size: int) -> int:
    """Map a small shift at inference resolution back to original-image pixels."""
    short = max(1, min(int(image.shape[0]), int(image.shape[1])))
    edge = max(1, int(edge_size))
    return max(1, int(round(abs(shift_infer_px) * short / edge)))


def _shift_rgb(image: np.ndarray, dy: int, dx: int) -> np.ndarray:
    if dy == 0 and dx == 0:
        return image
    h, w = image.shape[:2]
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(
        image,
        m,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _brightness_contrast_rgb(
    image: np.ndarray,
    brightness: float = 1.0,
    contrast: float = 1.0,
) -> np.ndarray:
    x = image.astype(np.float32)
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = (x - mean) * float(contrast) + mean
    x = x * float(brightness)
    return np.clip(x, 0, 255).astype(np.uint8)


def build_gold_calibration_augs(
    image_gold: np.ndarray,
    *,
    edge_size: int = 672,
) -> list[np.ndarray]:
    """Compact spatial + photometric augs for normal-distance estimation."""
    def sx(infer_px: int) -> int:
        return _inference_shift_to_orig_px(image_gold, infer_px, edge_size)

    s2, s8, s16 = sx(2), sx(8), sx(16)
    specs: list[tuple[int, int, float, float]] = [
        (0, s2, 1.0, 1.0),
        (s2, 0, 1.0, 1.0),
        (0, s8, 1.0, 1.0),
        (s8, 0, 1.0, 1.0),
        (0, s16, 1.0, 1.0),
        (s16, 0, 1.0, 1.0),
        (0, 0, 0.88, 1.0),
        (0, 0, 1.12, 1.0),
        (0, 0, 1.0, 0.88),
        (0, 0, 1.0, 1.12),
        (s8, s8, 0.95, 1.05),
    ]
    augs: list[np.ndarray] = []
    for dy, dx, bri, con in specs:
        img = _shift_rgb(image_gold, dy, dx)
        if bri != 1.0 or con != 1.0:
            img = _brightness_contrast_rgb(img, brightness=bri, contrast=con)
        augs.append(img)
    return augs


_CALIB_CACHE_MAX = 32
_calib_cache: OrderedDict[str, tuple[float, float, dict]] = OrderedDict()


def _calib_cache_key(
    image_refs: list[np.ndarray],
    *,
    edge_size: int,
    local_radius: int,
    n_last_layers: int,
    fallback_d_hi: float,
    fallback_d_lo: float,
) -> str:
    h = hashlib.sha1()
    h.update(f"e{int(edge_size)}|r{int(local_radius)}|L{int(n_last_layers)}|".encode())
    h.update(f"hi{float(fallback_d_hi):.6f}|lo{float(fallback_d_lo):.6f}|".encode())
    for img in image_refs:
        arr = np.ascontiguousarray(img)
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def summarize_normal_distances(
    distances: np.ndarray,
    *,
    percentile: float = DEFAULT_CALIB_PERCENTILE,
    d_hi_min: float = DEFAULT_CALIB_D_HI_MIN,
    d_hi_max: float = DEFAULT_CALIB_D_HI_MAX,
    fallback_d_hi: float = DEFAULT_SCORE_D_HI,
    fallback_d_lo: float = DEFAULT_SCORE_D_LO,
    margin: float = 1.5,
) -> tuple[float, float, dict]:
    """Map a pool of normal cosine distances → (d_lo, d_hi, stats)."""
    flat = np.asarray(distances, dtype=np.float64).ravel()
    flat = flat[np.isfinite(flat)]
    if flat.size < 16:
        return float(fallback_d_lo), float(fallback_d_hi), {
            "score_calibrated": False,
            "calib_reason": "too_few_samples",
            "calib_n_distances": int(flat.size),
            "score_d_lo": float(fallback_d_lo),
            "score_d_hi": float(fallback_d_hi),
        }

    raw_hi = float(np.percentile(flat, float(percentile)))
    # Margin above observed normal extreme so OK variation does not saturate to 1.
    d_hi = float(np.clip(raw_hi * float(margin), float(d_hi_min), float(d_hi_max)))
    d_lo = float(fallback_d_lo)
    if not np.isfinite(d_hi) or d_hi <= d_lo + 1e-4:
        return d_lo, float(fallback_d_hi), {
            "score_calibrated": False,
            "calib_reason": "invalid_percentile",
            "calib_n_distances": int(flat.size),
            "calib_d_hi_raw": raw_hi,
            "score_d_lo": d_lo,
            "score_d_hi": float(fallback_d_hi),
        }

    return d_lo, d_hi, {
        "score_calibrated": True,
        "calib_reason": "ok",
        "calib_percentile": float(percentile),
        "calib_margin": float(margin),
        "calib_n_distances": int(flat.size),
        "calib_d_p50": float(np.median(flat)),
        "calib_d_p95": float(np.percentile(flat, 95)),
        "calib_d_p99": float(np.percentile(flat, 99)),
        "calib_d_hi_raw": raw_hi,
        "calib_d_hi_min": float(d_hi_min),
        "calib_d_hi_max": float(d_hi_max),
        "score_d_lo": d_lo,
        "score_d_hi": d_hi,
    }


def calibrate_distance_range(
    image_refs: list[np.ndarray],
    features_refs: list[np.ndarray],
    grid_size: tuple[int, int],
    model,
    local_radius: int,
    *,
    fallback_d_hi: float = DEFAULT_SCORE_D_HI,
    fallback_d_lo: float = DEFAULT_SCORE_D_LO,
    percentile: float = DEFAULT_CALIB_PERCENTILE,
    d_hi_min: float = DEFAULT_CALIB_D_HI_MIN,
    d_hi_max: float = DEFAULT_CALIB_D_HI_MAX,
    use_cache: bool = True,
) -> tuple[float, float, dict]:
    """Estimate normal cosine-distance scale from gold templates.

    - ≥2 golds: pairwise distances with the production ``local_radius``
    - always: primary gold vs shift/brightness/contrast augs
      (same-position + production local radius)

    Results are cached per gold pixel content + edge/radius/layers so repeat
    tests on the same template(s) do not re-run ~10 forward passes.
    """
    edge_size = int(getattr(model, "smaller_edge_size", 672))
    n_layers = int(getattr(model, "n_last_layers", 1))
    cache_key = None
    if use_cache and image_refs:
        cache_key = _calib_cache_key(
            image_refs,
            edge_size=edge_size,
            local_radius=local_radius,
            n_last_layers=n_layers,
            fallback_d_hi=fallback_d_hi,
            fallback_d_lo=fallback_d_lo,
        )
        hit = _calib_cache.get(cache_key)
        if hit is not None:
            _calib_cache.move_to_end(cache_key)
            d_lo, d_hi, stats = hit
            out = dict(stats)
            out["calib_cache_hit"] = True
            return d_lo, d_hi, out

    t0 = time.perf_counter()
    if not image_refs or not features_refs:
        return float(fallback_d_lo), float(fallback_d_hi), {
            "score_calibrated": False,
            "calib_reason": "no_gold",
            "score_d_lo": float(fallback_d_lo),
            "score_d_hi": float(fallback_d_hi),
            "calib_cache_hit": False,
            "calib_ms": 0.0,
        }

    chunks: list[np.ndarray] = []
    n_cross = 0
    n_aug = 0

    n = len(features_refs)
    if n >= 2:
        for i in range(n):
            for j in range(i + 1, n):
                d = local_patch_distances(
                    features_refs[i],
                    features_refs[j],
                    grid_size,
                    local_radius,
                )
                chunks.append(np.asarray(d, dtype=np.float32).ravel())
                n_cross += 1

    primary = image_refs[0]
    feat0 = features_refs[0]
    for aug in build_gold_calibration_augs(primary, edge_size=edge_size):
        try:
            feat_a, gs = extract_ref_features(aug, model)
        except Exception:
            continue
        if gs != grid_size:
            continue
        d0 = local_patch_distances(feat0, feat_a, grid_size, radius=0)
        chunks.append(np.asarray(d0, dtype=np.float32).ravel())
        if local_radius > 0:
            d_loc = local_patch_distances(
                feat0, feat_a, grid_size, radius=local_radius
            )
            chunks.append(np.asarray(d_loc, dtype=np.float32).ravel())
        n_aug += 1

    if not chunks:
        return float(fallback_d_lo), float(fallback_d_hi), {
            "score_calibrated": False,
            "calib_reason": "no_calib_distances",
            "calib_n_cross_pairs": n_cross,
            "calib_n_augs": n_aug,
            "score_d_lo": float(fallback_d_lo),
            "score_d_hi": float(fallback_d_hi),
            "calib_cache_hit": False,
            "calib_ms": (time.perf_counter() - t0) * 1000.0,
        }

    pooled = np.concatenate(chunks, axis=0)
    d_lo, d_hi, stats = summarize_normal_distances(
        pooled,
        percentile=percentile,
        d_hi_min=d_hi_min,
        d_hi_max=d_hi_max,
        fallback_d_hi=fallback_d_hi,
        fallback_d_lo=fallback_d_lo,
    )
    stats["calib_n_cross_pairs"] = n_cross
    stats["calib_n_augs"] = n_aug
    stats["calib_n_templates"] = n
    stats["calib_cache_hit"] = False
    stats["calib_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

    if cache_key is not None:
        # Store a copy without per-call timing flags for reuse
        stored = {k: v for k, v in stats.items() if k not in ("calib_cache_hit", "calib_ms")}
        _calib_cache[cache_key] = (d_lo, d_hi, stored)
        _calib_cache.move_to_end(cache_key)
        while len(_calib_cache) > _CALIB_CACHE_MAX:
            _calib_cache.popitem(last=False)

    return d_lo, d_hi, stats


def fixed_anomaly_map(
    distances: np.ndarray,
    *,
    d_lo: float = DEFAULT_SCORE_D_LO,
    d_hi: float = DEFAULT_SCORE_D_HI,
    eps: float = 1e-6,
) -> tuple[np.ndarray, dict]:
    """Fixed-range stretch of cosine distance into ≈[0, 1].

    ``s = clip((d - d_lo) / (d_hi - d_lo), 0, 1)``.
    With defaults d_lo=0, d_hi=0.2: anything ≥0.2 → 1, below is linearly stretched.
    """
    span = max(float(d_hi) - float(d_lo), eps)
    d = np.asarray(distances, dtype=np.float64)
    s = np.clip((d - float(d_lo)) / span, 0.0, 1.0).astype(np.float32)
    stats = {
        "score_map": "fixed_range",
        "score_d_lo": float(d_lo),
        "score_d_hi": float(d_hi),
    }
    return s, stats


def relative_anomaly_map(
    distances: np.ndarray,
    *,
    z0: float = DEFAULT_SCORE_Z0,
    tau: float = DEFAULT_SCORE_TAU,
    trim_top_pct: float = DEFAULT_SCORE_TRIM_TOP_PCT,
    min_scale: float = DEFAULT_SCORE_MIN_SCALE,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Convert raw cosine distances to relative soft scores in ≈[0, 1].

    Background is estimated with median + MAD on bulk patches (optionally
    dropping the highest ``trim_top_pct`` to reduce defect contamination).

    Soft score uses a linear map::

        z = (d - med) / max(1.4826*mad, min_scale)
        s = clip((z - z0) / tau, 0, 1)

    Returns ``(score_s, z, stats)`` with the same shape as ``distances``.
    """
    flat = np.asarray(distances, dtype=np.float64).ravel()
    if flat.size == 0:
        empty = np.asarray(distances, dtype=np.float32)
        return empty, empty.copy(), {
            "bg_median": 0.0,
            "bg_mad": 0.0,
            "score_z0": float(z0),
            "score_tau": float(tau),
            "trim_top_pct": float(trim_top_pct),
            "min_scale": float(min_scale),
        }

    if trim_top_pct > 0 and flat.size > 10:
        keep = flat <= np.percentile(flat, 100.0 - float(trim_top_pct))
        bulk = flat[keep] if np.any(keep) else flat
    else:
        bulk = flat

    med = float(np.median(bulk))
    mad = float(np.median(np.abs(bulk - med)))
    scale = max(1.4826 * mad + eps, float(min_scale), eps)
    z = ((np.asarray(distances, dtype=np.float64) - med) / scale).astype(np.float32)
    z_cap = max(float(tau), eps)
    s = np.clip((z.astype(np.float64) - float(z0)) / z_cap, 0.0, 1.0).astype(np.float32)
    stats = {
        "bg_median": med,
        "bg_mad": mad,
        "score_z0": float(z0),
        "score_tau": float(tau),
        "trim_top_pct": float(trim_top_pct),
        "min_scale": float(min_scale),
        "bg_scale": float(scale),
        "score_map": "linear_z",
    }
    return s, z, stats


def apply_score_mode(
    raw_map: np.ndarray,
    *,
    score_mode: str = DEFAULT_SCORE_MODE,
    score_z0: float = DEFAULT_SCORE_Z0,
    score_tau: float = DEFAULT_SCORE_TAU,
    trim_top_pct: float = DEFAULT_SCORE_TRIM_TOP_PCT,
    min_scale: float = DEFAULT_SCORE_MIN_SCALE,
    score_d_lo: float = DEFAULT_SCORE_D_LO,
    score_d_hi: float = DEFAULT_SCORE_D_HI,
) -> tuple[np.ndarray, float, dict]:
    """Pick active patch map + image-level score for fixed / relative / raw."""
    mode = (score_mode or DEFAULT_SCORE_MODE).strip().lower()
    raw_flat = np.asarray(raw_map, dtype=np.float32).ravel()
    raw_score = float(mean_top1p(raw_flat))

    if mode == "raw":
        meta = {
            "score_mode": "raw",
            "raw_anomaly_score": raw_score,
            "score_map": "raw_cosine",
            "bg_median": None,
            "bg_mad": None,
            "score_z0": None,
            "score_tau": None,
            "trim_top_pct": None,
            "min_scale": None,
            "bg_scale": None,
            "score_d_lo": None,
            "score_d_hi": None,
        }
        return np.asarray(raw_map, dtype=np.float32), raw_score, meta

    if mode == "fixed":
        s, stats = fixed_anomaly_map(raw_map, d_lo=score_d_lo, d_hi=score_d_hi)
        anomaly_score = float(mean_top1p(s.ravel()))
        meta = {
            "score_mode": "fixed",
            "raw_anomaly_score": raw_score,
            **stats,
        }
        return s, anomaly_score, meta

    if mode == "relative":
        s, z, stats = relative_anomaly_map(
            raw_map,
            z0=score_z0,
            tau=score_tau,
            trim_top_pct=trim_top_pct,
            min_scale=min_scale,
        )
        anomaly_score = float(mean_top1p(s.ravel()))
        meta = {
            "score_mode": "relative",
            "raw_anomaly_score": raw_score,
            "relative_z_top1p": float(mean_top1p(z.ravel())),
            **stats,
        }
        return s, anomaly_score, meta

    raise ValueError(
        f"Unknown score_mode={score_mode!r}; use 'fixed', 'relative', or 'raw'"
    )


def score_image(
    image_test: np.ndarray,
    image_ref: np.ndarray | list[np.ndarray],
    model,
    local_radius: int = 1,
    features_ref: np.ndarray | None = None,
    ref_grid_size: tuple[int, int] | None = None,
    features_refs: list[np.ndarray] | None = None,
    score_mode: str = DEFAULT_SCORE_MODE,
    score_z0: float = DEFAULT_SCORE_Z0,
    score_tau: float = DEFAULT_SCORE_TAU,
    trim_top_pct: float = DEFAULT_SCORE_TRIM_TOP_PCT,
    score_d_lo: float = DEFAULT_SCORE_D_LO,
    score_d_hi: float = DEFAULT_SCORE_D_HI,
    score_calibrate: bool = DEFAULT_SCORE_CALIBRATE,
):
    """Compare test vs one or more golds; local_radius=1 → 3x3 neighbors per gold.

    Multi-template: for each test patch, take min distance across all golds'
    local neighborhoods (N templates × (2r+1)^2 candidates).

    Pass ``features_refs`` (or single ``features_ref``) to skip gold re-extraction.

    ``score_mode='fixed'`` (default): ``s=clip(d/d_hi,0,1)``. With
    ``score_calibrate=True``, ``d_hi`` is estimated from gold↔gold / gold augs;
    ``score_d_hi`` is only the fallback (default 0.2).
    ``score_mode='relative'``: image MAD z → soft ≈[0,1] (experimental).
    ``score_mode='raw'``: keep cosine distances (legacy).

    Returns ``(anomaly_score, patch_map, grid_size, image_test, score_meta)``.
    ``patch_map`` is the active map used for thresholding/display.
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
    raw_map = distances.reshape(grid_size)

    use_d_lo = float(score_d_lo)
    use_d_hi = float(score_d_hi)
    calib_meta: dict = {
        "score_calibrated": False,
        "calib_reason": "disabled",
    }
    mode = (score_mode or DEFAULT_SCORE_MODE).strip().lower()
    if mode == "fixed" and score_calibrate:
        use_d_lo, use_d_hi, calib_meta = calibrate_distance_range(
            image_refs,
            features_refs,
            grid_size,
            model,
            local_radius,
            fallback_d_hi=score_d_hi,
            fallback_d_lo=score_d_lo,
        )

    patch_map, anomaly_score, score_meta = apply_score_mode(
        raw_map,
        score_mode=score_mode,
        score_z0=score_z0,
        score_tau=score_tau,
        trim_top_pct=trim_top_pct,
        score_d_lo=use_d_lo,
        score_d_hi=use_d_hi,
    )
    score_meta["raw_heat_max"] = float(raw_map.max())
    score_meta["raw_heat_p99"] = float(np.percentile(raw_map, 99))
    score_meta.update(calib_meta)
    # Prefer calibrated endpoints in meta even if apply_score_mode also wrote them
    score_meta["score_d_lo"] = use_d_lo
    score_meta["score_d_hi"] = use_d_hi
    return anomaly_score, patch_map, grid_size, image_test, score_meta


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
        "--score-mode",
        choices=["fixed", "relative", "raw"],
        default=DEFAULT_SCORE_MODE,
        help=(
            "fixed=clip(d/d_hi)≈[0,1] (default d_hi=0.2); "
            "relative=MAD z map; raw=cosine distance"
        ),
    )
    parser.add_argument(
        "--score-d-hi",
        type=float,
        default=DEFAULT_SCORE_D_HI,
        help=(
            f"Fixed-mode fallback d_hi when calibration off/fails "
            f"(default: {DEFAULT_SCORE_D_HI})"
        ),
    )
    parser.add_argument(
        "--score-d-lo",
        type=float,
        default=DEFAULT_SCORE_D_LO,
        help=f"Fixed-mode cosine distance mapped to 0.0 (default: {DEFAULT_SCORE_D_LO})",
    )
    parser.add_argument(
        "--score-calibrate",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_SCORE_CALIBRATE,
        help="Auto-estimate d_hi from gold cross-match + small augs (default: on)",
    )
    parser.add_argument(
        "--score-z0",
        type=float,
        default=DEFAULT_SCORE_Z0,
        help=f"Relative-mode z offset (default: {DEFAULT_SCORE_Z0})",
    )
    parser.add_argument(
        "--score-tau",
        type=float,
        default=DEFAULT_SCORE_TAU,
        help=f"Relative-mode z span to soft=1 (default: {DEFAULT_SCORE_TAU})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=(
            "Defect threshold on active score map "
            f"(default: {DEFAULT_THRESHOLD_FIXED} for fixed, "
            f"{DEFAULT_THRESHOLD_RELATIVE} for relative, "
            f"{DEFAULT_THRESHOLD_RAW} for raw)"
        ),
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
    if args.threshold is None:
        if args.score_mode == "fixed":
            args.threshold = DEFAULT_THRESHOLD_FIXED
        elif args.score_mode == "relative":
            args.threshold = DEFAULT_THRESHOLD_RELATIVE
        else:
            args.threshold = DEFAULT_THRESHOLD_RAW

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
        score, patch_map, grid_size, image_scored, score_meta = score_image(
            image_test,
            image_refs,
            model,
            local_radius=args.local_radius,
            score_mode=args.score_mode,
            score_z0=args.score_z0,
            score_tau=args.score_tau,
            score_d_lo=args.score_d_lo,
            score_d_hi=args.score_d_hi,
            score_calibrate=args.score_calibrate,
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
            **score_meta,
            "outputs": {
                "result_image": str(result_img_path),
                "mask_png": str(mask_path),
                "soft_map_png": str(soft_path),
            },
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"\nAnomaly score: {score:.4f}  (mode={args.score_mode})")
        if score_meta.get("raw_anomaly_score") is not None and args.score_mode != "raw":
            print(f"Raw cosine top1p: {score_meta['raw_anomaly_score']:.4f}")
            if args.score_mode == "fixed":
                print(
                    f"Fixed map d_hi={score_meta.get('score_d_hi'):.4f} "
                    f"(calibrated={score_meta.get('score_calibrated')}, "
                    f"reason={score_meta.get('calib_reason')})"
                )
            if score_meta.get("bg_median") is not None:
                print(
                    f"BG median/MAD: {score_meta.get('bg_median'):.5f} / "
                    f"{score_meta.get('bg_mad'):.5f}"
                )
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

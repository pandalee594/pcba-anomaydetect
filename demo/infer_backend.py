"""Shared inference helpers for the HTML demo server."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANOMALY_DINO = ROOT / "AnomalyDINO"
sys.path.insert(0, str(ANOMALY_DINO))

from run_zip_anomalydino import (  # noqa: E402
    DEFAULT_SCORE_CALIBRATE,
    DEFAULT_SCORE_D_HI,
    DEFAULT_SCORE_D_LO,
    DEFAULT_SCORE_MODE,
    DEFAULT_SCORE_TAU,
    DEFAULT_SCORE_Z0,
    DEFAULT_THRESHOLD_FIXED,
    DEFAULT_THRESHOLD_RAW,
    DEFAULT_THRESHOLD_RELATIVE,
    extract_ref_features,
    extract_zip,
    find_zip_images,
    load_model,
    load_rgb,
    resize_to_match,
    score_image,
)

DEFAULT_MAX_EDGE = 1024
DEFAULT_EDGE_SIZE = 672
PATCH_SIZE = 16
JPEG_QUALITY = 82
DEFAULT_WEIGHTS_ID = "dinov3_vits16_pretrain_lvd1689m-08c60483"

WEIGHTS_DIR = ROOT / "dinov3_weight"
RUNS_DIR = ROOT / "runs"
LORA_MERGED = RUNS_DIR / "dinov3_lora_pcba" / "dinov3_vits16_pcba_lora_merged.pth"

# filename pattern (lower) -> model alias for load_model
_ARCH_RULES = [
    ("vits16plus", "dinov3-vits16plus", "ViT-S/16+"),
    ("vitb16", "dinov3-vitb16", "ViT-B/16"),
    ("vitl16", "dinov3-vitl16", "ViT-L/16"),
    ("vits16", "dinov3-vits16", "ViT-S/16"),
]

# Shorter-edge resize before ViT; must be multiple of patch_size (16).
EDGE_SIZE_OPTIONS = [
    {"value": 672, "label": "标准 672", "hint": "默认，速度最快"},
    {"value": 896, "label": "精细 896", "hint": "小目标略好，约 1.8× 算力"},
    {"value": 1024, "label": "高清 1024", "hint": "patch 更细，约 2.3× 算力"},
    {"value": 1344, "label": "超清 1344", "hint": "小缺陷推荐，约 4× 算力"},
    {"value": 1680, "label": "极清 1680", "hint": "约 6× 算力"},
    {"value": 2016, "label": "2000+ · 2016", "hint": "最高常用档，约 9× 算力"},
    {"value": 2240, "label": "极限 2240", "hint": "最细 patch，显存/耗时最高"},
]

# Experimental: concat last N ViT blocks. Default 1 = original top-only (easy rollback).
DEFAULT_FEATURE_LAYERS = 1
FEATURE_LAYER_OPTIONS = [
    {"value": 1, "label": "仅顶层", "hint": "默认 · 可回退"},
    {"value": 2, "label": "末 2 层", "hint": "顶层 + 稍浅一层"},
    {"value": 4, "label": "末 4 层拼接", "hint": "实验 · 中高+顶层融合"},
]

SCORE_MODE_OPTIONS = [
    {
        "value": "fixed",
        "label": "固定 · 金板标定 d_hi",
        "hint": "金↔金/小扰动估 d_hi，再 clip(d/d_hi)；失败回退 0.2",
        "default_threshold": DEFAULT_THRESHOLD_FIXED,
    },
    {
        "value": "raw",
        "label": "原始 cosine 距离",
        "hint": "旧行为；默认 thr≈0.3–0.4",
        "default_threshold": 0.3,
    },
    {
        "value": "relative",
        "label": "相对分 · MAD→0–1",
        "hint": "实验 · 图内归一化，良品易误报",
        "default_threshold": DEFAULT_THRESHOLD_RELATIVE,
    },
]


def normalize_score_mode(mode: str | None) -> str:
    m = (mode or DEFAULT_SCORE_MODE).strip().lower()
    allowed = {o["value"] for o in SCORE_MODE_OPTIONS}
    return m if m in allowed else DEFAULT_SCORE_MODE


def default_threshold_for_mode(score_mode: str) -> float:
    mode = normalize_score_mode(score_mode)
    for o in SCORE_MODE_OPTIONS:
        if o["value"] == mode:
            return float(o["default_threshold"])
    return DEFAULT_THRESHOLD_RELATIVE


_model_cache: dict[tuple[str, int, str, int], object] = {}

# Gold template patch features: reuse when only the test image changes.
_GOLD_FEAT_CACHE_MAX = 16
_gold_feat_cache: OrderedDict[str, dict] = OrderedDict()


def _gold_cache_key(
    image_gold: np.ndarray, edge_size: int, weights_id: str, feature_layers: int = 1
) -> str:
    arr = np.ascontiguousarray(image_gold)
    h = hashlib.sha1()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(arr.tobytes())
    h.update(f"|{int(edge_size)}|{weights_id}|L{int(feature_layers)}".encode("utf-8"))
    return h.hexdigest()


def peek_gold_cache(cache_key: str) -> dict | None:
    """Return cache entry without extracting; refreshes LRU order."""
    cached = _gold_feat_cache.get(cache_key)
    if cached is None:
        return None
    _gold_feat_cache.move_to_end(cache_key)
    return cached


def _get_or_extract_gold_features(
    image_gold: np.ndarray,
    model,
    *,
    edge_size: int,
    weights_id: str,
    feature_layers: int = 1,
) -> tuple[str, np.ndarray, tuple[int, int], bool, float]:
    """Return (cache_key, features, grid_size, cache_hit, gold_feat_ms)."""
    key = _gold_cache_key(image_gold, edge_size, weights_id, feature_layers)
    cached = peek_gold_cache(key)
    if cached is not None:
        return key, cached["features_ref"], cached["grid_size"], True, 0.0

    t0 = time.perf_counter()
    features_ref, grid_size = extract_ref_features(image_gold, model)
    gold_ms = (time.perf_counter() - t0) * 1000.0
    _gold_feat_cache[key] = {
        "features_ref": features_ref,
        "grid_size": grid_size,
        "image_gold": image_gold,
        "edge_size": int(edge_size),
        "weights_id": weights_id,
        "feature_layers": int(feature_layers),
    }
    while len(_gold_feat_cache) > _GOLD_FEAT_CACHE_MAX:
        _gold_feat_cache.popitem(last=False)
    return key, features_ref, grid_size, False, gold_ms


def infer_arch_from_name(name: str) -> tuple[str, str] | None:
    """Return (model_alias, short_label) from a weight filename/stem."""
    low = name.lower()
    for key, alias, label in _ARCH_RULES:
        if key in low:
            return alias, label
    return None


def _human_size(n_bytes: int) -> str:
    mb = n_bytes / (1024 * 1024)
    if mb >= 100:
        return f"{mb:.0f} MB"
    return f"{mb:.1f} MB"


def _weight_entry(path: Path, *, kind: str) -> dict | None:
    if path.suffix.lower() != ".pth":
        return None
    if not path.name.lower().startswith("dinov3") and "lora" not in path.name.lower():
        return None
    arch = infer_arch_from_name(path.name)
    if arch is None:
        return None
    model_name, arch_label = arch
    stem = path.stem
    size = path.stat().st_size if path.is_file() else 0
    if kind == "lora" or "lora" in stem.lower() or "pcba" in stem.lower():
        label = f"PCBA LoRA · {arch_label}"
        hint = f"微调合并权重 · {_human_size(size)}"
    else:
        label = f"原版 {arch_label}"
        hint = f"{path.name} · {_human_size(size)}"
    return {
        "id": stem,
        "label": label,
        "hint": hint,
        "path": str(path.resolve()),
        "model": model_name,
        "available": path.is_file(),
        "kind": kind,
    }


def list_weight_options() -> list[dict]:
    """Scan dinov3_weight/ and runs/ for DINOv3 .pth packs (refreshable)."""
    by_path: dict[str, dict] = {}

    if WEIGHTS_DIR.is_dir():
        for path in sorted(WEIGHTS_DIR.glob("*.pth")):
            entry = _weight_entry(path, kind="pretrained")
            if entry and entry["available"]:
                by_path[entry["path"]] = entry

    candidates = []
    if LORA_MERGED.is_file():
        candidates.append(LORA_MERGED)
    if RUNS_DIR.is_dir():
        candidates.extend(sorted(RUNS_DIR.rglob("dinov3*.pth")))
        candidates.extend(sorted(RUNS_DIR.rglob("*lora*merged*.pth")))
    for path in candidates:
        entry = _weight_entry(path, kind="lora")
        if entry and entry["available"]:
            by_path[entry["path"]] = entry

    opts = list(by_path.values())
    opts.sort(
        key=lambda o: (
            0 if o.get("kind") == "pretrained" else 1,
            {"dinov3-vits16": 0, "dinov3-vits16plus": 1, "dinov3-vitb16": 2, "dinov3-vitl16": 3}.get(
                o.get("model"), 9
            ),
            o["label"],
        )
    )
    return opts


def resolve_weights(weights_id: str | None) -> tuple[str, str, str]:
    """Return (weights_id, weights_path, model_name)."""
    wid = (weights_id or DEFAULT_WEIGHTS_ID).strip() or DEFAULT_WEIGHTS_ID
    # legacy / short aliases
    aliases = {
        "pretrained": DEFAULT_WEIGHTS_ID,
        "pcba_lora": LORA_MERGED.stem,
    }
    wid = aliases.get(wid, wid)

    for opt in list_weight_options():
        if opt["id"] == wid:
            if not opt["available"]:
                raise FileNotFoundError(
                    f"Weight pack not found: {wid} ({opt.get('path')})"
                )
            return wid, opt["path"], opt["model"]
    raise ValueError(
        f"Unknown weights_id: {wid}. Choose from {[o['id'] for o in list_weight_options()]}"
    )


def normalize_edge_size(edge_size: int) -> int:
    edge_size = int(edge_size)
    lo = EDGE_SIZE_OPTIONS[0]["value"]
    hi = EDGE_SIZE_OPTIONS[-1]["value"]
    edge_size = max(lo, min(hi, edge_size))
    edge_size = (edge_size // PATCH_SIZE) * PATCH_SIZE
    return max(lo, edge_size)


def normalize_feature_layers(n: int) -> int:
    n = int(n)
    allowed = {o["value"] for o in FEATURE_LAYER_OPTIONS}
    if n in allowed:
        return n
    return DEFAULT_FEATURE_LAYERS


def get_model(
    device: str = "cuda",
    edge_size: int = DEFAULT_EDGE_SIZE,
    weights_id: str = DEFAULT_WEIGHTS_ID,
    feature_layers: int = DEFAULT_FEATURE_LAYERS,
):
    edge_size = normalize_edge_size(edge_size)
    feature_layers = normalize_feature_layers(feature_layers)
    wid, weights_path, model_name = resolve_weights(weights_id)
    key = (device, edge_size, wid, feature_layers)
    if key not in _model_cache:
        print(
            f"Loading model={model_name} weights_id={wid} "
            f"edge={edge_size} layers={feature_layers} path={weights_path}"
        )
        _model_cache[key] = load_model(
            model_name,
            device,
            edge_size,
            weights=weights_path,
            n_last_layers=feature_layers,
        )
    return _model_cache[key]


def read_upload_image(file_storage) -> np.ndarray:
    data = file_storage.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot decode image: {getattr(file_storage, 'filename', '?')}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_for_web(image: np.ndarray, max_edge: int = DEFAULT_MAX_EDGE) -> np.ndarray:
    h, w = image.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return image
    scale = max_edge / long_edge
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def encode_jpeg_b64(image_rgb: np.ndarray, quality: int = JPEG_QUALITY) -> str:
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def approx_patch_px(original_size: list[int], grid_size: list[int]) -> tuple[int, int]:
    oh, ow = int(original_size[0]), int(original_size[1])
    gh, gw = int(grid_size[0]), int(grid_size[1])
    return int(round(oh / gh)), int(round(ow / gw))


def build_result_dict(
    *,
    source_label: str,
    score: float,
    patch_map: np.ndarray,
    grid_size: tuple[int, int],
    image_gold: np.ndarray,
    image_scored: np.ndarray,
    edge_size: int,
    local_radius: int,
    max_display_edge: int,
    default_threshold: float,
    weights_id: str = DEFAULT_WEIGHTS_ID,
    feature_layers: int = DEFAULT_FEATURE_LAYERS,
    timing: dict | None = None,
    num_templates: int = 1,
    score_meta: dict | None = None,
) -> dict:
    gold_web = resize_for_web(image_gold, max_display_edge)
    test_web = resize_for_web(image_scored, max_display_edge)
    orig = [int(image_scored.shape[0]), int(image_scored.shape[1])]
    patch_h, patch_w = approx_patch_px(orig, list(grid_size))
    wlabel = next(
        (o["label"] for o in list_weight_options() if o["id"] == weights_id),
        weights_id,
    )
    flabel = next(
        (o["label"] for o in FEATURE_LAYER_OPTIONS if o["value"] == int(feature_layers)),
        f"末 {feature_layers} 层",
    )
    sm = score_meta or {}
    score_mode = normalize_score_mode(sm.get("score_mode", DEFAULT_SCORE_MODE))
    smode_label = next(
        (o["label"] for o in SCORE_MODE_OPTIONS if o["value"] == score_mode),
        score_mode,
    )

    result = {
        "id": source_label,
        "backbone": "dinov3",
        "weights_id": weights_id,
        "weights_label": wlabel,
        "edge_size": int(edge_size),
        "feature_layers": int(feature_layers),
        "feature_layers_label": flabel,
        "num_templates": int(num_templates),
        "anomaly_score": float(score),
        "heat_max": float(patch_map.max()),
        "heat_p99": float(np.percentile(patch_map, 99)),
        "grid_size": [int(grid_size[0]), int(grid_size[1])],
        "patch_px_original": [patch_h, patch_w],
        "image_size": [int(test_web.shape[0]), int(test_web.shape[1])],
        "original_size": orig,
        "local_radius": int(local_radius),
        "patch_map": patch_map.astype(np.float32).reshape(-1).tolist(),
        "default_threshold": float(default_threshold),
        "score_mode": score_mode,
        "score_mode_label": smode_label,
        "gold_image": encode_jpeg_b64(gold_web),
        "test_image": encode_jpeg_b64(test_web),
    }
    for key in (
        "raw_anomaly_score",
        "bg_median",
        "bg_mad",
        "bg_scale",
        "score_z0",
        "score_tau",
        "trim_top_pct",
        "min_scale",
        "score_d_lo",
        "score_d_hi",
        "score_map",
        "score_calibrated",
        "calib_reason",
        "calib_d_p50",
        "calib_d_p99",
        "calib_d_hi_raw",
        "calib_n_augs",
        "calib_n_cross_pairs",
        "calib_cache_hit",
        "calib_ms",
        "relative_z_top1p",
        "raw_heat_max",
        "raw_heat_p99",
    ):
        if key in sm and sm[key] is not None:
            result[key] = sm[key]
    if timing:
        result["timing"] = timing
        result["inference_ms"] = float(timing.get("total_ms", 0.0))
        result["gold_cache_hit"] = bool(timing.get("gold_cache_hit", False))
    return result


def run_pair_inference(
    image_gold: np.ndarray | list[np.ndarray] | None,
    image_test: np.ndarray,
    *,
    device: str = "cuda",
    edge_size: int = DEFAULT_EDGE_SIZE,
    local_radius: int = 1,
    max_display_edge: int = DEFAULT_MAX_EDGE,
    default_threshold: float | None = None,
    source_label: str = "custom",
    weights_id: str = DEFAULT_WEIGHTS_ID,
    feature_layers: int = DEFAULT_FEATURE_LAYERS,
    gold_cache_key: str | None = None,
    gold_cache_keys: list[str] | None = None,
    score_mode: str = DEFAULT_SCORE_MODE,
    score_z0: float = DEFAULT_SCORE_Z0,
    score_tau: float = DEFAULT_SCORE_TAU,
    score_d_lo: float = DEFAULT_SCORE_D_LO,
    score_d_hi: float = DEFAULT_SCORE_D_HI,
    score_calibrate: bool = DEFAULT_SCORE_CALIBRATE,
) -> dict:
    """Score test vs one or more golds (patch-wise min over templates × local nbhd).

    Pass ``gold_cache_keys`` (and ``image_gold=None``) to skip re-uploading golds.
    """
    t_all = time.perf_counter()
    edge_size = normalize_edge_size(edge_size)
    feature_layers = normalize_feature_layers(feature_layers)
    score_mode = normalize_score_mode(score_mode)
    if default_threshold is None:
        default_threshold = default_threshold_for_mode(score_mode)
    wid, _path, model_name = resolve_weights(weights_id)
    model = get_model(device, edge_size, wid, feature_layers=feature_layers)

    keys_in = None
    if gold_cache_keys:
        keys_in = [k.strip() for k in gold_cache_keys if k and str(k).strip()]
    elif gold_cache_key and str(gold_cache_key).strip():
        # comma-joined multi key from older single-field clients
        raw = str(gold_cache_key).strip()
        keys_in = [k for k in raw.split(",") if k]

    image_golds: list[np.ndarray]
    features_refs: list[np.ndarray]
    cache_keys: list[str]
    grid_size: tuple[int, int]
    gold_ms = 0.0
    hits = 0

    if image_gold is None:
        if not keys_in:
            raise ValueError("Need gold image(s) or gold_cache_key(s)")
        image_golds = []
        features_refs = []
        cache_keys = []
        grid_size = None  # type: ignore
        for key in keys_in:
            cached = peek_gold_cache(key)
            if cached is None:
                raise KeyError(
                    f"gold_cache_key expired or unknown: {key[:12]}… "
                    "请重新上传金版图"
                )
            if (
                int(cached.get("edge_size", edge_size)) != edge_size
                or cached.get("weights_id") != wid
                or int(cached.get("feature_layers", 1)) != feature_layers
            ):
                raise KeyError(
                    "金版缓存与当前 edge-size / 权重 / 特征层 不匹配，请重新上传金版图"
                )
            image_golds.append(cached["image_gold"])
            features_refs.append(cached["features_ref"])
            cache_keys.append(key)
            if grid_size is None:
                grid_size = cached["grid_size"]
            elif cached["grid_size"] != grid_size:
                raise KeyError("金版缓存网格尺寸不一致，请重新上传金版图")
            hits += 1
        cache_hit = hits == len(cache_keys)
    else:
        if isinstance(image_gold, (list, tuple)):
            image_golds = list(image_gold)
        else:
            image_golds = [image_gold]
        if not image_golds:
            raise ValueError("Need at least one gold image")
        primary = image_golds[0]
        image_golds = [primary] + [
            resize_to_match(g, primary) for g in image_golds[1:]
        ]

        features_refs = []
        cache_keys = []
        grid_size = None  # type: ignore
        for g in image_golds:
            key, feat, gs, hit, ms = _get_or_extract_gold_features(
                g,
                model,
                edge_size=edge_size,
                weights_id=wid,
                feature_layers=feature_layers,
            )
            if grid_size is None:
                grid_size = gs
            elif gs != grid_size:
                raise RuntimeError(
                    f"Gold patch grids differ across templates: {grid_size} vs {gs}"
                )
            features_refs.append(feat)
            cache_keys.append(key)
            gold_ms += ms
            if hit:
                hits += 1
        cache_hit = hits == len(cache_keys) and len(cache_keys) > 0

    assert grid_size is not None
    primary_gold = image_golds[0]
    num_templates = len(features_refs)

    t_score = time.perf_counter()
    score, patch_map, grid_size, image_scored, score_meta = score_image(
        image_test,
        primary_gold,
        model,
        local_radius=local_radius,
        features_refs=features_refs,
        ref_grid_size=grid_size,
        score_mode=score_mode,
        score_z0=score_z0,
        score_tau=score_tau,
        score_d_lo=score_d_lo,
        score_d_hi=score_d_hi,
        score_calibrate=score_calibrate,
    )
    score_ms = (time.perf_counter() - t_score) * 1000.0
    total_ms = (time.perf_counter() - t_all) * 1000.0

    timing = {
        "total_ms": round(total_ms, 1),
        "gold_feat_ms": round(gold_ms, 1),
        "test_and_match_ms": round(score_ms, 1),
        "calib_ms": float(score_meta.get("calib_ms", 0.0) or 0.0),
        "calib_cache_hit": bool(score_meta.get("calib_cache_hit", False)),
        "gold_cache_hit": cache_hit,
        "num_templates": num_templates,
        "gold_cache_hits": hits,
    }

    result = build_result_dict(
        source_label=source_label,
        score=score,
        patch_map=patch_map,
        grid_size=grid_size,
        image_gold=primary_gold,
        image_scored=image_scored,
        edge_size=edge_size,
        local_radius=local_radius,
        max_display_edge=max_display_edge,
        default_threshold=default_threshold,
        weights_id=wid,
        feature_layers=feature_layers,
        timing=timing,
        num_templates=num_templates,
        score_meta=score_meta,
    )
    result["model"] = model_name
    result["gold_cache_key"] = ",".join(cache_keys)
    result["gold_cache_keys"] = cache_keys
    hit_tag = "HIT" if cache_hit else ("PARTIAL" if hits else "MISS")
    print(
        f"[infer] {source_label} edge={edge_size} layers={feature_layers} "
        f"score={score_mode} templates={num_templates} gold_cache={hit_tag} "
        f"d_hi={result.get('score_d_hi')} calib={result.get('score_calibrated')}"
        f"{'/HIT' if timing.get('calib_cache_hit') else ''} "
        f"total={timing['total_ms']:.1f}ms "
        f"(gold={timing['gold_feat_ms']:.1f}ms, "
        f"test+match={timing['test_and_match_ms']:.1f}ms, "
        f"calib={timing['calib_ms']:.1f}ms)"
    )
    return result


def run_zip_inference(
    zip_path: Path,
    *,
    device: str = "cuda",
    edge_size: int = DEFAULT_EDGE_SIZE,
    local_radius: int = 1,
    max_display_edge: int = DEFAULT_MAX_EDGE,
    default_threshold: float | None = None,
    source_label: str | None = None,
    weights_id: str = DEFAULT_WEIGHTS_ID,
    feature_layers: int = DEFAULT_FEATURE_LAYERS,
    score_mode: str = DEFAULT_SCORE_MODE,
    score_z0: float = DEFAULT_SCORE_Z0,
    score_tau: float = DEFAULT_SCORE_TAU,
    score_d_lo: float = DEFAULT_SCORE_D_LO,
    score_d_hi: float = DEFAULT_SCORE_D_HI,
    score_calibrate: bool = DEFAULT_SCORE_CALIBRATE,
) -> dict:
    edge_size = normalize_edge_size(edge_size)
    image_golds, image_test, gold_names, test_name = _load_zip_pair(zip_path)
    result = run_pair_inference(
        image_golds,
        image_test,
        device=device,
        edge_size=edge_size,
        local_radius=local_radius,
        max_display_edge=max_display_edge,
        default_threshold=default_threshold,
        source_label=source_label or zip_path.stem,
        weights_id=weights_id,
        feature_layers=feature_layers,
        score_mode=score_mode,
        score_z0=score_z0,
        score_tau=score_tau,
        score_d_lo=score_d_lo,
        score_d_hi=score_d_hi,
        score_calibrate=score_calibrate,
    )
    result["zip_path"] = str(zip_path.resolve())
    result["gold_file"] = gold_names[0]
    result["gold_files"] = gold_names
    result["test_file"] = test_name
    return result


# Decoded gold/test RGB from preset zips (avoid re-unzip on every sample click).
_PRESET_RGB_CACHE_MAX = 8
_preset_rgb_cache: OrderedDict[str, dict] = OrderedDict()


def _load_zip_pair(
    zip_path: Path,
) -> tuple[list[np.ndarray], np.ndarray, list[str], str]:
    key = str(zip_path.resolve())
    cached = _preset_rgb_cache.get(key)
    if cached is not None:
        _preset_rgb_cache.move_to_end(key)
        return (
            cached["image_golds"],
            cached["image_test"],
            cached["gold_files"],
            cached["test_file"],
        )

    tmp_root = Path(tempfile.mkdtemp(prefix="demo_infer_"))
    try:
        extract_dir = extract_zip(zip_path, tmp_root)
        gold_paths, test_path = find_zip_images(extract_dir)
        image_golds = [load_rgb(p) for p in gold_paths]
        image_test = load_rgb(test_path)
        entry = {
            "image_golds": image_golds,
            "image_test": image_test,
            "gold_files": [p.name for p in gold_paths],
            "test_file": test_path.name,
        }
        _preset_rgb_cache[key] = entry
        while len(_preset_rgb_cache) > _PRESET_RGB_CACHE_MAX:
            _preset_rgb_cache.popitem(last=False)
        return (
            image_golds,
            image_test,
            entry["gold_files"],
            entry["test_file"],
        )
    finally:
        import shutil

        shutil.rmtree(tmp_root, ignore_errors=True)


def load_preset_meta(
    sample_dir: Path,
    max_display_edge: int = DEFAULT_MAX_EDGE,
    edge_size: int | None = None,
    weights_id: str = DEFAULT_WEIGHTS_ID,
    feature_layers: int = DEFAULT_FEATURE_LAYERS,
    score_mode: str = DEFAULT_SCORE_MODE,
    score_z0: float = DEFAULT_SCORE_Z0,
    score_tau: float = DEFAULT_SCORE_TAU,
    score_d_lo: float = DEFAULT_SCORE_D_LO,
    score_d_hi: float = DEFAULT_SCORE_D_HI,
    score_calibrate: bool = DEFAULT_SCORE_CALIBRATE,
    default_threshold: float | None = None,
) -> dict:
    """Always run live inference so the UI can show timing (gold features may cache)."""
    meta_path = sample_dir / "meta.json"
    disk_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    requested_edge = normalize_edge_size(
        edge_size if edge_size is not None else int(disk_meta.get("edge_size", DEFAULT_EDGE_SIZE))
    )
    wid, _path, _model = resolve_weights(weights_id)
    feature_layers = normalize_feature_layers(feature_layers)
    score_mode = normalize_score_mode(score_mode)
    if default_threshold is None:
        default_threshold = default_threshold_for_mode(score_mode)

    zip_path = Path(disk_meta.get("zip_path", ""))
    if not zip_path.is_file():
        raise FileNotFoundError(f"Preset zip missing: {zip_path}")

    meta = run_zip_inference(
        zip_path,
        edge_size=requested_edge,
        max_display_edge=max_display_edge,
        default_threshold=default_threshold,
        source_label=disk_meta.get("id", sample_dir.name),
        weights_id=wid,
        feature_layers=feature_layers,
        score_mode=score_mode,
        score_z0=score_z0,
        score_tau=score_tau,
        score_d_lo=score_d_lo,
        score_d_hi=score_d_hi,
        score_calibrate=score_calibrate,
    )

    # Prefer exported web jpgs when present (stable preview); keep live patch_map + timing.
    gold_path = sample_dir / "gold.jpg"
    test_path = sample_dir / "test.jpg"
    if gold_path.is_file() and test_path.is_file():
        gold = cv2.cvtColor(cv2.imread(str(gold_path)), cv2.COLOR_BGR2RGB)
        test = cv2.cvtColor(cv2.imread(str(test_path)), cv2.COLOR_BGR2RGB)
        gold = resize_for_web(gold, max_display_edge)
        test = resize_for_web(test, max_display_edge)
        meta["image_size"] = [int(test.shape[0]), int(test.shape[1])]
        meta["gold_image"] = encode_jpeg_b64(gold)
        meta["test_image"] = encode_jpeg_b64(test)
    if "weights_label" not in meta:
        meta["weights_label"] = next(
            (o["label"] for o in list_weight_options() if o["id"] == meta["weights_id"]),
            meta["weights_id"],
        )
    if "patch_px_original" not in meta and "original_size" in meta and "grid_size" in meta:
        ph, pw = approx_patch_px(meta["original_size"], meta["grid_size"])
        meta["patch_px_original"] = [ph, pw]
    return meta

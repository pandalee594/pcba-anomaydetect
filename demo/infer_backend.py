"""Shared inference helpers for the HTML demo server."""

from __future__ import annotations

import base64
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANOMALY_DINO = ROOT / "AnomalyDINO"
sys.path.insert(0, str(ANOMALY_DINO))

from run_zip_anomalydino import (  # noqa: E402
    extract_zip,
    find_zip_images,
    load_model,
    load_rgb,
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

_model_cache: dict[tuple[str, int, str], object] = {}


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


def get_model(
    device: str = "cuda",
    edge_size: int = DEFAULT_EDGE_SIZE,
    weights_id: str = DEFAULT_WEIGHTS_ID,
):
    edge_size = normalize_edge_size(edge_size)
    wid, weights_path, model_name = resolve_weights(weights_id)
    key = (device, edge_size, wid)
    if key not in _model_cache:
        print(
            f"Loading model={model_name} weights_id={wid} "
            f"edge={edge_size} path={weights_path}"
        )
        _model_cache[key] = load_model(
            model_name, device, edge_size, weights=weights_path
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
) -> dict:
    gold_web = resize_for_web(image_gold, max_display_edge)
    test_web = resize_for_web(image_scored, max_display_edge)
    orig = [int(image_scored.shape[0]), int(image_scored.shape[1])]
    patch_h, patch_w = approx_patch_px(orig, list(grid_size))
    wlabel = next(
        (o["label"] for o in list_weight_options() if o["id"] == weights_id),
        weights_id,
    )

    return {
        "id": source_label,
        "backbone": "dinov3",
        "weights_id": weights_id,
        "weights_label": wlabel,
        "edge_size": int(edge_size),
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
        "gold_image": encode_jpeg_b64(gold_web),
        "test_image": encode_jpeg_b64(test_web),
    }


def run_pair_inference(
    image_gold: np.ndarray,
    image_test: np.ndarray,
    *,
    device: str = "cuda",
    edge_size: int = DEFAULT_EDGE_SIZE,
    local_radius: int = 1,
    max_display_edge: int = DEFAULT_MAX_EDGE,
    default_threshold: float = 0.3,
    source_label: str = "custom",
    weights_id: str = DEFAULT_WEIGHTS_ID,
) -> dict:
    edge_size = normalize_edge_size(edge_size)
    wid, _path, model_name = resolve_weights(weights_id)
    model = get_model(device, edge_size, wid)
    score, patch_map, grid_size, image_scored = score_image(
        image_test, image_gold, model, local_radius=local_radius
    )
    result = build_result_dict(
        source_label=source_label,
        score=score,
        patch_map=patch_map,
        grid_size=grid_size,
        image_gold=image_gold,
        image_scored=image_scored,
        edge_size=edge_size,
        local_radius=local_radius,
        max_display_edge=max_display_edge,
        default_threshold=default_threshold,
        weights_id=wid,
    )
    result["model"] = model_name
    return result


def run_zip_inference(
    zip_path: Path,
    *,
    device: str = "cuda",
    edge_size: int = DEFAULT_EDGE_SIZE,
    local_radius: int = 1,
    max_display_edge: int = DEFAULT_MAX_EDGE,
    default_threshold: float = 0.3,
    source_label: str | None = None,
    weights_id: str = DEFAULT_WEIGHTS_ID,
) -> dict:
    edge_size = normalize_edge_size(edge_size)
    tmp_root = Path(tempfile.mkdtemp(prefix="demo_infer_"))
    try:
        extract_dir = extract_zip(zip_path, tmp_root)
        gold_path, test_path = find_zip_images(extract_dir)
        image_gold = load_rgb(gold_path)
        image_test = load_rgb(test_path)
        result = run_pair_inference(
            image_gold,
            image_test,
            device=device,
            edge_size=edge_size,
            local_radius=local_radius,
            max_display_edge=max_display_edge,
            default_threshold=default_threshold,
            source_label=source_label or zip_path.stem,
            weights_id=weights_id,
        )
        result["zip_path"] = str(zip_path.resolve())
        result["gold_file"] = gold_path.name
        result["test_file"] = test_path.name
        return result
    finally:
        import shutil

        shutil.rmtree(tmp_root, ignore_errors=True)


def load_preset_meta(
    sample_dir: Path,
    max_display_edge: int = DEFAULT_MAX_EDGE,
    edge_size: int | None = None,
    weights_id: str = DEFAULT_WEIGHTS_ID,
) -> dict:
    meta_path = sample_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cached_edge = int(meta.get("edge_size", DEFAULT_EDGE_SIZE))
    requested_edge = normalize_edge_size(edge_size if edge_size is not None else cached_edge)
    wid, _path, _model = resolve_weights(weights_id)

    # Cached assets were exported with default vits16 + default edge; re-run when either differs.
    need_rerun = (
        requested_edge != cached_edge
        or wid != DEFAULT_WEIGHTS_ID
        or "patch_map" not in meta
    )
    if need_rerun:
        zip_path = Path(meta.get("zip_path", ""))
        if not zip_path.is_file():
            raise FileNotFoundError(f"Preset zip missing: {zip_path}")
        meta = run_zip_inference(
            zip_path,
            edge_size=requested_edge,
            max_display_edge=max_display_edge,
            default_threshold=float(meta.get("default_threshold", 0.3)),
            source_label=meta.get("id", sample_dir.name),
            weights_id=wid,
        )

    gold = cv2.cvtColor(cv2.imread(str(sample_dir / "gold.jpg")), cv2.COLOR_BGR2RGB)
    test = cv2.cvtColor(cv2.imread(str(sample_dir / "test.jpg")), cv2.COLOR_BGR2RGB)
    gold = resize_for_web(gold, max_display_edge)
    test = resize_for_web(test, max_display_edge)
    meta["image_size"] = [int(test.shape[0]), int(test.shape[1])]
    meta["gold_image"] = encode_jpeg_b64(gold)
    meta["test_image"] = encode_jpeg_b64(test)
    meta["weights_id"] = meta.get("weights_id", wid)
    if "weights_label" not in meta:
        meta["weights_label"] = next(
            (o["label"] for o in list_weight_options() if o["id"] == meta["weights_id"]),
            meta["weights_id"],
        )
    if "patch_px_original" not in meta and "original_size" in meta and "grid_size" in meta:
        ph, pw = approx_patch_px(meta["original_size"], meta["grid_size"])
        meta["patch_px_original"] = [ph, pw]
    return meta

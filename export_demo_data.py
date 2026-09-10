#!/usr/bin/env python3
"""Export gold/test images + patch distance map for the HTML threshold demo."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
ANOMALY_DINO = ROOT / "AnomalyDINO"
sys.path.insert(0, str(ANOMALY_DINO))

from run_zip_anomalydino import (  # noqa: E402
    extract_zip,
    find_zip_images,
    load_model,
    load_rgb,
    score_image,
)

DEFAULT_OUT = ROOT / "demo" / "assets"
MAX_DISPLAY_EDGE = 1024


def resize_for_web(image: np.ndarray, max_edge: int) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = 1.0
    long_edge = max(h, w)
    if long_edge > max_edge:
        scale = max_edge / long_edge
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return image, scale


def export_sample(
    zip_path: Path,
    out_dir: Path,
    model,
    local_radius: int,
    max_edge: int,
    edge_size: int,
) -> dict:
    tmp_root = Path(tempfile.mkdtemp(prefix="demo_export_"))
    try:
        extract_dir = extract_zip(zip_path, tmp_root)
        gold_paths, test_path = find_zip_images(extract_dir)

        image_refs = [load_rgb(p) for p in gold_paths]
        image_test = load_rgb(test_path)
        image_ref = image_refs[0]
        score, patch_map, grid_size, _image, score_meta = score_image(
            image_test, image_refs, model, local_radius=local_radius
        )

        gold_web, _ = resize_for_web(image_ref, max_edge)
        test_web, _ = resize_for_web(image_test, max_edge)

        sample_dir = out_dir / zip_path.stem
        sample_dir.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(
            str(sample_dir / "gold.jpg"),
            cv2.cvtColor(gold_web, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 90],
        )
        cv2.imwrite(
            str(sample_dir / "test.jpg"),
            cv2.cvtColor(test_web, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 90],
        )

        flat_map = patch_map.astype(np.float32).reshape(-1).tolist()
        meta = {
            "id": zip_path.stem,
            "zip_path": str(zip_path.resolve()),
            "gold_file": gold_paths[0].name,
            "gold_files": [p.name for p in gold_paths],
            "num_templates": len(gold_paths),
            "test_file": test_path.name,
            "backbone": "dinov3-vits16",
            "anomaly_score": float(score),
            "heat_max": float(patch_map.max()),
            "heat_p99": float(np.percentile(patch_map, 99)),
            "grid_size": [int(grid_size[0]), int(grid_size[1])],
            "image_size": [int(test_web.shape[0]), int(test_web.shape[1])],
            "original_size": [int(image_test.shape[0]), int(image_test.shape[1])],
            "local_radius": int(local_radius),
            "edge_size": int(edge_size),
            "patch_map": flat_map,
            "default_threshold": (
                0.5
                if score_meta.get("score_mode") in ("fixed", "relative")
                else 0.3
            ),
            **{k: v for k, v in score_meta.items() if v is not None},
        }
        (sample_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )
        return meta
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export demo assets from zip files.")
    parser.add_argument(
        "zip_paths",
        nargs="*",
        type=Path,
        help="Zip files (default: data/*.zip)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output directory (default: {DEFAULT_OUT})",
    )
    parser.add_argument("--model", default="dinov3-vits16")
    parser.add_argument("--edge-size", type=int, default=672)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-radius", type=int, default=1)
    parser.add_argument("--max-edge", type=int, default=MAX_DISPLAY_EDGE)
    parser.add_argument("--weights", type=str, default=None)
    args = parser.parse_args()

    zip_paths = args.zip_paths or sorted((ROOT / "data").glob("*.zip"))
    if not zip_paths:
        raise SystemExit("No zip files found.")

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {args.model}")
    model = load_model(args.model, args.device, args.edge_size, weights=args.weights)

    catalog = []
    for zip_path in zip_paths:
        zip_path = zip_path.resolve()
        print(f"Exporting {zip_path.name} ...")
        meta = export_sample(
            zip_path,
            out_dir,
            model,
            args.local_radius,
            args.max_edge,
            args.edge_size,
        )
        catalog.append(
            {
                "id": meta["id"],
                "anomaly_score": meta["anomaly_score"],
                "heat_max": meta["heat_max"],
                "heat_p99": meta["heat_p99"],
            }
        )

    index = {"samples": catalog, "backbone": "dinov3-vits16"}
    (out_dir / "index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Done. {len(catalog)} sample(s) -> {out_dir}")


if __name__ == "__main__":
    main()

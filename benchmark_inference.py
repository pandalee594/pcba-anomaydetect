#!/usr/bin/env python3
"""Benchmark inference latency for one gold/test zip pair."""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ANOMALY_DINO = ROOT / "AnomalyDINO"
sys.path.insert(0, str(ANOMALY_DINO))

from run_zip_anomalydino import (  # noqa: E402
    build_defect_mask,
    extract_zip,
    find_zip_images,
    load_model,
    load_rgb,
    score_image,
    upsample_heat_map,
)

try:
    import torch
except ImportError:
    torch = None


def sync_device(device: str) -> None:
    if device == "cuda" and torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def gpu_memory_mb(device: str) -> dict[str, float | None]:
    if device != "cuda" or torch is None or not torch.cuda.is_available():
        return {
            "allocated_mb": None,
            "reserved_mb": None,
            "peak_allocated_mb": None,
            "peak_reserved_mb": None,
        }
    return {
        "allocated_mb": torch.cuda.memory_allocated() / (1024**2),
        "reserved_mb": torch.cuda.memory_reserved() / (1024**2),
        "peak_allocated_mb": torch.cuda.max_memory_allocated() / (1024**2),
        "peak_reserved_mb": torch.cuda.max_memory_reserved() / (1024**2),
    }


def print_gpu_memory(label: str, device: str) -> None:
    mem = gpu_memory_mb(device)
    if mem["allocated_mb"] is None:
        print(f"{label}: CUDA not available")
        return
    print(
        f"{label}: "
        f"allocated={mem['allocated_mb']:.1f} MB  "
        f"reserved={mem['reserved_mb']:.1f} MB  "
        f"peak_allocated={mem['peak_allocated_mb']:.1f} MB  "
        f"peak_reserved={mem['peak_reserved_mb']:.1f} MB"
    )


def reset_gpu_peak_stats(device: str) -> None:
    if device == "cuda" and torch is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, p))


def summarize(name: str, times_s: list[float]) -> None:
    ms = [t * 1000 for t in times_s]
    print(
        f"{name:16s}  "
        f"mean={statistics.mean(ms):7.1f} ms  "
        f"median={statistics.median(ms):7.1f} ms  "
        f"p95={percentile(ms, 95):7.1f} ms  "
        f"min={min(ms):7.1f} ms  "
        f"max={max(ms):7.1f} ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark inference time for one zip (gold vs test)."
    )
    parser.add_argument("zip_path", type=Path, help="Path to input zip")
    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
        help="Timed iterations after warmup (default: 100)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Warmup iterations before timing (default: 5)",
    )
    parser.add_argument(
        "--model",
        default="dinov3-vits16",
        help="Backbone model (default: dinov3-vits16)",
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
        help="Local patch compare radius (default: 1)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Threshold for postprocess benchmark (default: 0.3)",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional DINOv3 weights path",
    )
    args = parser.parse_args()

    zip_path = args.zip_path.resolve()
    if not zip_path.is_file():
        raise SystemExit(f"Zip not found: {zip_path}")

    tmp_root = Path(tempfile.mkdtemp(prefix="bench_anomalydino_"))
    try:
        extract_dir = extract_zip(zip_path, tmp_root)
        gold_paths, test_path = find_zip_images(extract_dir)
        image_refs = [load_rgb(p) for p in gold_paths]
        image_test = load_rgb(test_path)
        image_ref = image_refs[0]

        print(f"Zip: {zip_path.name}")
        print(f"Golds ({len(gold_paths)}): {[p.name for p in gold_paths]}")
        print(f"Test: {test_path.name}")
        print(f"Image shape: {image_ref.shape}")
        print(f"Model: {args.model}  device: {args.device}  edge-size: {args.edge_size}")
        print(f"Warmup: {args.warmup}  timed iterations: {args.iterations}")
        print()

        t0 = time.perf_counter()
        model = load_model(args.model, args.device, args.edge_size, weights=args.weights)
        sync_device(args.device)
        model_load_s = time.perf_counter() - t0
        print(f"Model load: {model_load_s * 1000:.1f} ms")
        print_gpu_memory("GPU after model load", args.device)
        print()

        for _ in range(args.warmup):
            score_image(
                image_test,
                image_refs,
                model,
                local_radius=args.local_radius,
            )
            sync_device(args.device)

        reset_gpu_peak_stats(args.device)

        infer_times: list[float] = []
        post_times: list[float] = []
        total_times: list[float] = []

        last_score = 0.0
        last_grid = (0, 0)
        for _ in range(args.iterations):
            sync_device(args.device)
            t_start = time.perf_counter()

            score, patch_map, grid_size, image_scored, _score_meta = score_image(
                image_test,
                image_refs,
                model,
                local_radius=args.local_radius,
            )
            sync_device(args.device)
            infer_s = time.perf_counter() - t_start

            t_post = time.perf_counter()
            full_map = upsample_heat_map(patch_map, image_scored.shape)
            build_defect_mask(
                full_map,
                threshold=args.threshold,
                dilate_px=0,
            )
            post_s = time.perf_counter() - t_post

            infer_times.append(infer_s)
            post_times.append(post_s)
            total_times.append(infer_s + post_s)
            last_score = score
            last_grid = grid_size

        print("Timing breakdown (per iteration):")
        summarize("inference", infer_times)
        summarize("postprocess", post_times)
        summarize("inference+post", total_times)
        print()
        print(f"Last anomaly score: {last_score:.4f}")
        print(f"Patch grid: {list(last_grid)}")
        print(
            f"Throughput: {args.iterations / sum(infer_times):.2f} images/s "
            f"(inference only)"
        )
        print()
        print_gpu_memory("GPU after timed loop (current)", args.device)
        print_gpu_memory("GPU peak during timed loop", args.device)
        if args.device == "cuda" and torch is not None and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total_mb = props.total_memory / (1024**2)
            peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
            print(f"GPU device: {props.name}  total_vram={total_mb:.0f} MB")
            print(f"Peak VRAM usage: {peak_mb:.1f} MB ({100 * peak_mb / total_mb:.1f}% of total)")
    finally:
        import shutil

        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()

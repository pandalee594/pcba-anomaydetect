#!/usr/bin/env python3
"""Flask server for the interactive PCBA threshold demo."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEMO_DIR = ROOT / "demo"
ASSETS_DIR = DEMO_DIR / "assets"

sys.path.insert(0, str(DEMO_DIR))
from infer_backend import (  # noqa: E402
    DEFAULT_EDGE_SIZE,
    DEFAULT_MAX_EDGE,
    DEFAULT_WEIGHTS_ID,
    EDGE_SIZE_OPTIONS,
    list_weight_options,
    load_preset_meta,
    read_upload_image,
    run_pair_inference,
)

try:
    from flask import Flask, jsonify, make_response, request, send_from_directory
except ImportError as exc:
    raise SystemExit("Flask required: python3 -m pip install flask") from exc

app = Flask(__name__, static_folder=str(DEMO_DIR), static_url_path="")


@app.after_request
def _no_cache_html(resp):
    if request.path in ("/", "/index.html") or str(resp.content_type or "").startswith("text/html"):
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Pragma"] = "no-cache"
    return resp


@app.route("/")
def index():
    resp = make_response(send_from_directory(DEMO_DIR, "index.html"))
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/assets/<path:filename>")
def assets(filename):
    return send_from_directory(ASSETS_DIR, filename)


@app.get("/api/samples")
def api_samples():
    index_path = ASSETS_DIR / "index.json"
    if not index_path.is_file():
        return jsonify({"samples": []})
    return jsonify(json.loads(index_path.read_text(encoding="utf-8")))


@app.get("/api/config")
def api_config():
    return jsonify(
        {
            "default_edge_size": DEFAULT_EDGE_SIZE,
            "edge_size_options": EDGE_SIZE_OPTIONS,
            "default_max_display_edge": DEFAULT_MAX_EDGE,
            "default_weights_id": DEFAULT_WEIGHTS_ID,
            "weight_options": list_weight_options(),
        }
    )


@app.get("/api/weights")
def api_weights():
    """Refreshable weight list (re-scans disk each call)."""
    return jsonify(
        {
            "default_weights_id": DEFAULT_WEIGHTS_ID,
            "weight_options": list_weight_options(),
        }
    )


@app.get("/api/sample/<sample_id>")
def api_sample(sample_id: str):
    sample_dir = ASSETS_DIR / sample_id
    if not sample_dir.is_dir():
        return jsonify({"error": "sample not found"}), 404
    max_edge = int(request.args.get("max_edge", DEFAULT_MAX_EDGE))
    edge_size = int(request.args.get("edge_size", DEFAULT_EDGE_SIZE))
    weights_id = request.args.get("weights_id", DEFAULT_WEIGHTS_ID)
    try:
        return jsonify(
            load_preset_meta(sample_dir, max_edge, edge_size, weights_id=weights_id)
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.post("/api/infer")
def api_infer():
    if "gold" not in request.files or "test" not in request.files:
        return jsonify({"error": "need gold and test image files"}), 400
    try:
        gold = read_upload_image(request.files["gold"])
        test = read_upload_image(request.files["test"])
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    max_edge = int(request.form.get("max_edge", DEFAULT_MAX_EDGE))
    edge_size = int(request.form.get("edge_size", DEFAULT_EDGE_SIZE))
    weights_id = request.form.get("weights_id", DEFAULT_WEIGHTS_ID)
    local_radius = int(request.form.get("local_radius", 1))
    threshold = float(request.form.get("default_threshold", 0.3))

    try:
        result = run_pair_inference(
            gold,
            test,
            edge_size=edge_size,
            local_radius=local_radius,
            max_display_edge=max_edge,
            default_threshold=threshold,
            source_label="custom",
            weights_id=weights_id,
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500
    return jsonify(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve PCBA threshold demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--preload", action="store_true", help="Load DINOv3 on startup")
    args = parser.parse_args()

    if args.preload:
        from infer_backend import get_model

        print("Preloading DINOv3 ViT-S …")
        get_model()
        print("Model ready.")

    url = f"http://{args.host}:{args.port}/"
    print(f"Demo: {url}")
    print("Upload custom gold/test in browser, or pick from sample list.")
    if not args.no_open:
        webbrowser.open(url)
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()

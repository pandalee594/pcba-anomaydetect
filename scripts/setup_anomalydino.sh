#!/usr/bin/env bash
# 拉取 AnomalyDINO 与 DINOv3 依赖（不纳入本仓库 git）
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
AD="$ROOT/AnomalyDINO"

if [[ ! -d "$AD/.git" ]]; then
  echo "[setup] clone AnomalyDINO ..."
  git clone --depth 1 https://github.com/liaochenlanruo/AnomalyDINO.git "$AD"
else
  echo "[setup] AnomalyDINO 已存在，跳过 clone"
fi

if [[ ! -d "$AD/dinov3/.git" ]]; then
  echo "[setup] clone DINOv3 into AnomalyDINO/dinov3 ..."
  git clone --depth 1 https://github.com/facebookresearch/dinov3.git "$AD/dinov3"
else
  echo "[setup] dinov3 已存在，跳过 clone"
fi

# 覆盖本仓库自定义 src（DINOv3 多 size 支持等）
VENDOR_SRC="$ROOT/vendor/anomalydino_src"
if [[ -d "$VENDOR_SRC" ]]; then
  echo "[setup] 安装 vendor/anomalydino_src -> AnomalyDINO/src/"
  mkdir -p "$AD/src"
  cp -a "$VENDOR_SRC/"*.py "$AD/src/"
fi

mkdir -p "$ROOT/dinov3_weight"
echo "[setup] 完成。请将 DINOv3 .pth 放入 dinov3_weight/"

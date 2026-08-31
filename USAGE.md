# PCBA 金版对照缺陷检测 — 使用说明与改动记录

基于 [AnomalyDINO](https://arxiv.org/abs/2405.14529) 改造的 **金版 (Gold) vs 测试图 (Test)** 缺陷检测方案。  
默认骨干：**DINOv3 ViT-S/16**，匹配方式：**同位置 + 局部邻域 (local-radius)**，无 ECC 对齐、无全局 memory bank。

工作目录：`/home/aoi/data/CODE/pre_label/morecomponent`

---

## 1. 方法简述

1. 将金版与测试图短边缩放到 `edge-size`（默认 672），用 DINOv3 提取 patch 特征（patch=16）。
2. 对每个测试 patch，在金版对应位置的 `(2r+1)×(2r+1)` 邻域内取 **最小余弦距离**（默认 `r=1` → 3×3）。
3. 距离图上采样为热力图，按阈值连通域得到缺陷框。
4. 图级分数：`mean_top1p`（最大 1% patch 距离的均值）。

**与原版 AnomalyDINO 的核心差异**：原版用多张正常图建全局 FAISS memory；本方案用 **单张金版 + 局部位置约束**，更适合已大致对齐的 PCBA AOI。

---

## 2. 环境与权重

### 依赖

- Python 3 + CUDA（推荐）
- 项目内 `AnomalyDINO/`（含本地 `dinov3` 仓库）
- 常用包：`torch`、`torchvision`、`opencv-python`、`numpy`、`Pillow`、`flask`（Demo 需要）

```bash
cd /home/aoi/data/CODE/pre_label/morecomponent
python3 -m pip install flask   # Demo 用
# AnomalyDINO 其它依赖见 AnomalyDINO/requirements.txt
```

### 权重

默认从本地加载（无需联网）：

```
dinov3_weight/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
```

也可指定：

```bash
--weights /path/to/xxx.pth
# 或环境变量 DINOV3_WEIGHTS
```

---

## 3. 数据格式

每个样本一个 zip，解压后需包含：

| 文件模式 | 含义 |
|----------|------|
| `tempImages@*.png` | 金版 Gold |
| `image@*.png` | 测试图 Test |

示例：`data/*.zip`

---

## 4. 批量 / 命令行预测

### 主入口（推荐）

```bash
cd /home/aoi/data/CODE/pre_label/morecomponent

# 单样本（DINOv3 推荐阈值约 0.3，dilate 可先关）
python3 run_zip_anomalydino.py data/2026_08_27-16_22_01.832.zip \
  --threshold 0.3 \
  --dilate 0

# 提高分辨率，利于小目标（更慢）
python3 run_zip_anomalydino.py data/xxx.zip \
  --edge-size 1344 \
  --threshold 0.3 \
  --dilate 0

# 全量
for z in data/*.zip; do
  python3 run_zip_anomalydino.py "$z" --threshold 0.3 --dilate 0
done
```

### 常用参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--model` | `dinov3-vits16` | 骨干；也可试 `dinov2_vits14` |
| `--edge-size` | `672` | 短边缩放；越大 patch 在原图上越小，小缺陷更好、更慢 |
| `--local-radius` | `1` | 金版邻域半径；0=仅同位置；1=3×3 |
| `--threshold` | `0.4` | **DINOv3 建议从 0.08～0.3 试**，不要照搬 DINOv2 的 0.5/0.6 |
| `--dilate` | `15` | 阈值后膨胀；误报多可先设 `0` |
| `--min-area` | `100` | 过滤小连通域（像素） |
| `--weights` | 自动本地 | DINOv3 `.pth` 路径 |
| `-o` | `results_anomalydino/` | 输出根目录 |

### 输出

每个样本目录（如 `results_anomalydino/<zip名>/`）：

- `result.png` — 左金版 \| 右测试图+缺陷框  
- `result.json` — 分数、阈值、`grid_size`、`defect_regions`、backbone 等  

### 其它脚本

```bash
# EfficientViT-B1 对照（结果在 results_efficientdino/）
python3 run_zip_efficientdino.py data/xxx.zip --threshold 0.3

# 推理耗时 / 显存
python3 benchmark_inference.py data/xxx.zip --edge-size 672
```

---

## 5. 在线 Demo（上传金版/测试图 + 调阈值）

### 启动

```bash
cd /home/aoi/data/CODE/pre_label/morecomponent

# 可选：导出预设样本缩略图（长边≤1024）
python3 export_demo_data.py data/*.zip

# 启动（--preload 预加载模型；改代码后需重启）
python3 run_demo.py --preload
# 浏览器打开 http://127.0.0.1:8765
```

端口占用时可：

```bash
python3 run_demo.py --preload --port 8766 --no-open
```

> 必须用 `run_demo.py`（Flask），不要用 `python -m http.server`，否则 `/api/infer`、`/api/config` 不可用。

### 页面用法

1. **预设样本**：下拉选择已导出样本，拖阈值看框。  
2. **自定义上传**：左右虚线框拖入金版 / 测试图（出现缩略图才算选中）→ 自动或点「运行检测」。  
3. **推理精度 edge-size**：672 / 896 / 1024 / 1344 / 1680 / **2016** / 2240；切换后会重新推理。  
4. 勾选「按 patch 画框」可看单 patch 粒度；统计栏有 `edge`、`patch≈`。

### Demo API（简要）

| 接口 | 说明 |
|------|------|
| `GET /api/config` | edge-size 选项 |
| `GET /api/samples` | 预设列表 |
| `GET /api/sample/<id>?edge_size=672` | 加载/按精度重算预设 |
| `POST /api/infer` | form：`gold`、`test` 文件；可选 `edge_size` |

展示图最长边默认缩到 **1024**（仅显示）；推理仍用原图 + 所选 `edge-size`。

---

## 6. 参数与效果经验（DINOv3）

| edge-size | 相对 672 | 用途 |
|-----------|----------|------|
| 672 | 1× | 默认，快 |
| 1344 | ~4× 算力 | 小缺陷常用 |
| 2016+ | ~9×+ | 最细，显存/时间高 |

阈值（`dilate=0` 时大致）：

- `0.08`：框多、易误报  
- `0.1`：仍可能有大连通区  
- **`0.3`**：大缺陷较稳、误报较少（可按料号再调）

注意：DINOv3 距离尺度 **小于** DINOv2，阈值不能直接复用旧经验。

---

## 7. 相对原版 AnomalyDINO 做了哪些修改

### 算法 / 匹配

| 原版 AnomalyDINO | 本项目 |
|------------------|--------|
| k-shot 正常图 → 全局 FAISS memory | **单张金版** |
| 测试 patch 全局 kNN（无位置约束） | **同位置 + local-radius 邻域** |
| 可选前景 mask / 旋转增强 | 关闭；整图比对 |
| 默认 DINOv2 | 默认 **DINOv3 ViT-S**（本地 repo + `.pth`） |
| MVTec 式目录 | zip：`tempImages@` + `image@` |
| 无 ECC | **不做 ECC**，靠邻域抗轻微偏移 |

仍保留：DINO patch 特征、余弦/归一化 L2 距离、`mean_top1p`、`dists2map` 热力。

### 工程文件（本仓库新增/改动）

| 路径 | 作用 |
|------|------|
| `run_zip_anomalydino.py` | 主推理：zip → `result.png` / `result.json` |
| `run_zip_efficientdino.py` | EfficientViT 对照 |
| `benchmark_inference.py` | 耗时与显存 |
| `AnomalyDINO/src/backbones.py` | 增加 `DINOv3Wrapper`、本地权重解析 |
| `export_demo_data.py` | 导出 Demo 预设 assets |
| `run_demo.py` | Flask Demo 服务 |
| `demo/infer_backend.py` | 上传推理、多 edge-size 缓存 |
| `demo/index.html` | 拖拽上传、阈值、精度档位 |
| `dinov3_weight/` | 本地 DINOv3 / EfficientViT 权重 |

### Demo 能力（后续迭加）

- 自定义金版/测试图拖拽上传（非原生 Browse）  
- 展示图缩放到长边 1024  
- 可选更高 `edge-size`（最高 2240）做高精度推理  
- 预设样本切换精度时按 zip 重新推理  

---

## 8. 方法定位（对内说明）

- **不是**全新范式，而是 AnomalyDINO / PatchCore 类方法的 **金版局部匹配** 场景化变体。  
- 可对标：AnomalyDINO、PatchCore、PaDiM、传统 AOI 金板比对（深度特征版）。  
- 更准确的称呼：**Reference-based / template-guided patch anomaly detection**。

---

## 9. 快速检查清单

1. 权重是否在 `dinov3_weight/`  
2. zip 内是否有 `tempImages@*.png` 与 `image@*.png`  
3. DINOv3 阈值是否用 **0.3 附近**，而非 0.5+  
4. Demo 是否用 `run_demo.py` 启动，改代码后是否重启  
5. 小目标是否提高 `--edge-size` / 页面精度档位  
6. 终端推理成功时应看到 `POST /api/infer`（上传）或批量脚本打印输出路径  

## 10. PCBA 无监督 LoRA 微调 DINOv3

目标：用文件夹里的金版/良品板卡图做域适应，**不需要缺陷标注**。脚本自带轻量 LoRA（不依赖 peft）。

### 数据

把图片都放在一个目录（支持子目录 `--recursive`）：

```
pcba_images/
  board_001.png
  board_002.jpg
  ...
```

### 训练

```bash
cd /home/aoi/data/CODE/pre_label/morecomponent

python3 finetune_dinov3_lora_pcba.py /path/to/pcba_images \
  --epochs 20 \
  --batch-size 16 \
  --img-size 336 \
  -o runs/dinov3_lora_pcba
```

默认会 **递归扫描子文件夹**；若只要当前目录一层，加 `--no-recursive`。

输出：

- `runs/dinov3_lora_pcba/lora.pt` — 适配器  
- `runs/dinov3_lora_pcba/dinov3_vits16_pcba_lora_merged.pth` — **合并后的完整权重**（推理用这个）

### 用微调权重推理

```bash
python3 run_zip_anomalydino.py data/xxx.zip \
  --weights runs/dinov3_lora_pcba/dinov3_vits16_pcba_lora_merged.pth \
  --threshold 0.3 \
  --dilate 0
```

Demo 目前默认加载原权重；要试微调权重可把合并后的 `.pth` 拷到 `dinov3_weight/` 或改 `demo/infer_backend.py` 里的加载路径。

### 建议

- 起步：几百张金版即可试；越多料号越好  
- 显存紧：减小 `--batch-size` / `--img-size`  
- 对比：同一 zip、同一阈值，分别用原权重与合并权重看漏检/误报  

---

*文档对应仓库当前实现；阈值与 edge-size 请按实际料号再标定。*

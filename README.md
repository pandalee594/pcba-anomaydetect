# PCBA 金版对照 · One-Shot 整版缺陷检测

基于 **AnomalyDINO + DINOv3** 的 **Gold vs Test** 整版缺陷检测：只需 **一张金版（良品参考图）**，即可对同料号测试板做像素级/区域级异常定位，无需大量缺陷标注、无需按缺陷类型训练分类器。

![Demo 截图：金版对照 + 在线阈值调参](docs/assets/demo_screenshot.png)

> 上图为在线 Demo：左侧金版，右侧测试图叠加缺陷框；可切换模型权重、推理精度（edge-size）、拖动阈值实时看框。

详细命令与参数见 [USAGE.md](USAGE.md)。

---

## 这是什么算法？

这是一套面向 **PCBA / AOI** 场景的 **One-Shot（单样本）整版缺陷检测** 方案：

| 特点 | 说明 |
|------|------|
| **One-Shot** | 每个料号只需 **1 张金版** 作参考，不必收集几百张缺陷样本做监督学习 |
| **整版检测** | 直接吃高分辨率整板图（如 4K 级），输出热力图与缺陷框，而不是只盯局部窗口 |
| **无需缺陷标签** | 本质是「相对金版哪里不像」，属于参考图引导的异常检测，不是缺陷分类 |
| **可在线调参** | Demo 里拖阈值即可权衡漏检 / 误报，适合工程落地标定 |

可对标：AnomalyDINO、PatchCore、PaDiM，以及传统 AOI「金板比对」的 **深度特征版**。  
更准确的称呼：**Reference-based / template-guided patch anomaly detection**（基于参考图的 patch 异常检测）。

---

## 原理（简要）

整体流程可以概括为四步：

1. **特征提取**  
   将金版与测试图短边缩放到指定 `edge-size`（如 672 / 1344），用 **DINOv3 Vision Transformer**（ViT-S/16 或 ViT-L/16）提取稠密 **patch 特征**（patch 边长 16）。

2. **局部邻域匹配（One-Shot 的关键）**  
   对测试图上每一个 patch，不在「全局记忆库」里乱找，而是只在金版 **同位置附近** 的 `(2r+1)×(2r+1)` 邻域内（默认 `r=1` → 3×3）计算特征距离，取 **最小余弦距离**。  
   - 同位置约束：适合已大致对齐的 AOI 整板图  
   - 小邻域：容忍轻微平移 / 对位误差，又不会把远处无关区域当成「正常参考」

3. **异常图 → 缺陷框**  
   得到的 patch 距离图上采样为热力图；再按阈值做二值化与连通域分析，得到缺陷框与图级分数（如 `mean_top1p`）。

4. **与原版 AnomalyDINO 的差异**  
   原版常用 **多张正常图 → 全局 FAISS memory + kNN**；本方案改为 **单张金版 + 局部位置约束**，更贴合「已有金版、板卡大致对齐」的产线 AOI 流程，也更符合 One-Shot 落地成本。

```
金版图 ──┐
         ├─→ DINOv3 patch 特征 ─→ 同位置局部邻域最小距离 ─→ 热力图 / 阈值 / 缺陷框
测试图 ──┘
```

**分辨率直觉**：`edge-size` 越大，每个 patch 对应原图像素越小，越利于检出小料缺失等细缺陷，但算力大致按边长平方增长（例如 1344 约是 672 的 4×）。

---

## 能检什么缺陷？

算法回答的是：**「相对这张金版，哪里外观/结构不一致」**，因此凡是在图像上造成明显外观差异的异常，一般都有机会被检出，例如：

| 类型 | 典型表现 |
|------|----------|
| **缺件 / 漏贴** | 金版有料、测试图空焊盘或少一颗电阻电容 |
| **多料 / 异物** | 多余元件、锡渣、胶渍、异物覆盖 |
| **错件 / 极性反** | 外形或丝印与金版明显不同（外观可分时） |
| **偏移 / 立碑等** | 位置或姿态相对金版偏差较大 |
| **表面异常** | 污染、刮伤、局部变色、明显焊锡异常等 |

**局限（需心里有数）**：

- 依赖金版与测试图 **大致对齐**；严重旋转/缩放/裁切不一致会拉高误报  
- 极细微、对比度极低的缺陷可能需要更大 `edge-size` 或调低阈值  
- 金版本身若有脏污/缺陷，会「教坏」比对基准  
- 本质是外观异常检测，**不能替代**电气测试或 X-Ray 等非外观手段

---

## 怎么用？

### 1. 在线 Demo（推荐先看效果）

```bash
# 1. 克隆本仓库
git clone git@github.com-personal:YOUR_USER/pcba-anomalydino.git
cd pcba-anomalydino

# 2. 拉取 AnomalyDINO / DINOv3 依赖（首次）
bash scripts/setup_anomalydino.sh

# 3. 放置 DINOv3 权重（本地，不上传 git）
#    dinov3_weight/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
#    来源：Meta DINOv3 申请页 或 公司内网存储

# 4. 启动 Demo
python3 run_demo.py --preload
# 浏览器打开 http://127.0.0.1:8765
```

页面用法：

1. **预设样本**：下拉选样本，拖动阈值看缺陷框实时变化  
2. **自定义上传**：分别拖入金版图与测试图 → 运行检测  
3. **推理精度 edge-size**：小缺陷建议 1344+；越大越慢、越吃显存  
4. 可勾选热力图、缺陷框、按 patch 画框、二值 mask 等可视化

> 必须用 `run_demo.py`（Flask），不要用 `python -m http.server`，否则推理 API 不可用。

### 2. 命令行 / 批量推理

每个样本一个 zip，内含：

| 文件模式 | 含义 |
|----------|------|
| `tempImages@*.png` | 金版 Gold |
| `image@*.png` | 测试图 Test |

```bash
# 单样本（DINOv3 阈值建议从 0.08～0.3 试起，勿照搬 DINOv2 的 0.5+）
python3 run_zip_anomalydino.py data/xxx.zip \
  --threshold 0.3 \
  --dilate 0

# 小缺陷提高分辨率
python3 run_zip_anomalydino.py data/xxx.zip \
  --edge-size 1344 \
  --threshold 0.3 \
  --dilate 0
```

输出目录含 `result.png`（左金版 \| 右测试图+框）与 `result.json`。

### 3. 常用调参建议

| 参数 | 建议 |
|------|------|
| `--threshold` | DINOv3 距离尺度偏小，常用 **0.2～0.4**；框太多就调高，漏检就调低 |
| `--edge-size` | 默认 672 快；小电阻/电容缺失试 **1344** |
| `--local-radius` | 默认 1（3×3）；对位很稳可试 0；轻微偏移可保持 1 |
| `--dilate` | 误报多时可先设 `0` 再观察 |

更多参数、LoRA 域适应微调、与原版差异对照，见 [USAGE.md](USAGE.md)。

---

## 仓库说明

| 包含 | 不包含（本地保留） |
|------|-------------------|
| 推理 / Demo / LoRA 训练脚本 | `data/` 产线样本 |
| `demo/` 前端与预设缩略图 | `dinov3_weight/` 预训练权重 |
| `vendor/anomalydino_src/` 自定义 backbone 等 | `AnomalyDINO/` 整目录（脚本 clone） |
| `docs/assets/` Demo 截图等文档资源 | `runs/` 训练产物 |

## 推到个人 GitHub（不影响公司全局 git 配置）

见 [docs/PERSONAL_GITHUB.md](docs/PERSONAL_GITHUB.md)。

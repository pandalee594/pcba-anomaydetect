# PCBA 金版对照缺陷检测

基于 AnomalyDINO + DINOv3 的 Gold vs Test 缺陷检测（单张金版 + 局部邻域匹配）。

详细用法见 [USAGE.md](USAGE.md)。

## 快速开始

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
# http://127.0.0.1:8765
```

## 仓库说明

| 包含 | 不包含（本地保留） |
|------|-------------------|
| 推理 / Demo / LoRA 训练脚本 | `data/` 产线样本 |
| `demo/` 前端与预设缩略图 | `dinov3_weight/` 预训练权重 |
| `vendor/anomalydino_src/` 自定义 backbone 等 | `AnomalyDINO/` 整目录（脚本 clone） |
| | `runs/` 训练产物 |

## 推到个人 GitHub（不影响公司全局 git 配置）

见 [docs/PERSONAL_GITHUB.md](docs/PERSONAL_GITHUB.md)。

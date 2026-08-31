#!/usr/bin/env python3
"""LoRA domain-adapt DINOv3 ViT-S on a folder of PCBA images (unsupervised).

No defect labels needed. Puts gold / good board images in one directory
(optionally nested subfolders; recursive scan is on by default), then trains a SimCLR-style contrastive objective so
patch features fit the PCBA domain better.

Example:
  python3 finetune_dinov3_lora_pcba.py /path/to/pcba_images \\
      --epochs 20 --batch-size 16 --img-size 336

Outputs under --output-dir (default: runs/dinov3_lora_pcba/):
  - lora.pt              LoRA adapter + meta (small)
  - dinov3_vits16_pcba_lora_merged.pth   full weights for --weights
  - train_log.json

Then run detection with:
  python3 run_zip_anomalydino.py data/xxx.zip \\
      --weights runs/dinov3_lora_pcba/dinov3_vits16_pcba_lora_merged.pth \\
      --threshold 0.3 --dilate 0
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
DINOV3_LOCAL = ROOT / "AnomalyDINO" / "dinov3"
DEFAULT_WEIGHTS = ROOT / "dinov3_weight" / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


# ---------------------------------------------------------------------------
# Minimal LoRA (no peft dependency)
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """Wrap an nn.Linear (or subclass) with low-rank adapters."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base)}")
        self.base = base
        self.rank = rank
        self.scaling = alpha / rank
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        in_f, out_f = base.in_features, base.out_features
        self.lora_A = nn.Parameter(torch.zeros(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base(x)
        lora_out = self.lora_dropout(x)
        lora_out = F.linear(lora_out, self.lora_A)
        lora_out = F.linear(lora_out, self.lora_B)
        return result + lora_out * self.scaling

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias


def _replace_module(root: nn.Module, name: str, new_mod: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def inject_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_suffixes: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2"),
) -> list[str]:
    """Replace matching Linear layers with LoRALinear. Returns wrapped names."""
    to_wrap: list[tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if any(name == s or name.endswith("." + s) for s in target_suffixes):
            to_wrap.append((name, mod))

    wrapped = []
    for name, mod in to_wrap:
        _replace_module(model, name, LoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout))
        wrapped.append(name)
    return wrapped


def lora_state_dict(model: nn.Module) -> dict:
    return {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if "lora_A" in k or "lora_B" in k
    }


def merge_lora_into_linear(model: nn.Module) -> nn.Module:
    """Bake LoRA into base Linear weights and restore plain Linear modules."""
    to_merge: list[tuple[str, LoRALinear]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            to_merge.append((name, mod))

    for name, mod in to_merge:
        with torch.no_grad():
            delta = (mod.lora_B @ mod.lora_A) * mod.scaling
            mod.base.weight.add_(delta.to(dtype=mod.base.weight.dtype))
        # Keep subclass type (e.g. LinearKMaskedBias)
        _replace_module(model, name, mod.base)
    return model


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def list_images(data_dir: Path, recursive: bool) -> list[Path]:
    if recursive:
        files = [p for p in data_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file()]
    else:
        files = [p for p in data_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS and p.is_file()]
    return sorted(files)


class TwoViewPCBA(Dataset):
    """Each item -> (view1, view2) tensors for contrastive learning."""

    def __init__(self, paths: list[Path], img_size: int):
        self.paths = paths
        # Mild augments suited to boards (color + crop); avoid destructive flips if you prefer
        self.tf = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    img_size,
                    scale=(0.4, 1.0),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomApply(
                    [transforms.ColorJitter(0.3, 0.3, 0.2, 0.05)],
                    p=0.8,
                ),
                transforms.RandomGrayscale(p=0.05),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        return self.tf(img), self.tf(img)


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------


def load_dinov3_vits16(weights: Path, device: str) -> nn.Module:
    if DINOV3_LOCAL.is_dir():
        sys.path.insert(0, str(DINOV3_LOCAL))
    from dinov3.hub.backbones import dinov3_vits16

    if not weights.is_file():
        raise FileNotFoundError(f"Weights not found: {weights}")
    print(f"Loading DINOv3 ViT-S from {weights}")
    model = dinov3_vits16(pretrained=True, weights=str(weights))
    return model.to(device)


class ContrastiveHead(nn.Module):
    def __init__(self, backbone: nn.Module, proj_dim: int = 256):
        super().__init__()
        self.backbone = backbone
        embed_dim = getattr(backbone, "embed_dim", 384)
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, proj_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # Mean of patch tokens (same space used at inference)
        patches = self.backbone.get_intermediate_layers(x, n=1)[0]  # B, N, C
        pooled = patches.mean(dim=1)
        z = self.projector(pooled)
        return F.normalize(z, dim=-1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode(x1), self.encode(x2)


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """SimCLR NT-Xent; z1/z2 already L2-normalized, shape (B, D)."""
    b = z1.size(0)
    z = torch.cat([z1, z2], dim=0)  # 2B, D
    sim = z @ z.T / temperature
    mask = torch.eye(2 * b, device=z.device, dtype=torch.bool)
    sim.masked_fill_(mask, -1e9)

    pos = torch.cat(
        [
            torch.arange(b, 2 * b, device=z.device),
            torch.arange(0, b, device=z.device),
        ],
        dim=0,
    )
    loss = F.cross_entropy(sim, pos)
    return loss


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"

    data_dir = Path(args.data_dir).resolve()
    if not data_dir.is_dir():
        raise SystemExit(f"Data folder not found: {data_dir}")

    paths = list_images(data_dir, recursive=args.recursive)
    if len(paths) < 2:
        raise SystemExit(
            f"Need at least 2 images in {data_dir} (found {len(paths)}). "
            "Put PCBA gold/good images as png/jpg in this folder."
        )
    print(f"Found {len(paths)} images under {data_dir} (recursive={args.recursive})")

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    backbone = load_dinov3_vits16(Path(args.weights), device)
    wrapped = inject_lora(
        backbone,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )
    print(f"LoRA wrapped {len(wrapped)} layers (rank={args.lora_rank}, alpha={args.lora_alpha})")
    if args.verbose:
        for n in wrapped:
            print(f"  - {n}")

    # Freeze everything except LoRA (+ projector)
    for p in backbone.parameters():
        p.requires_grad = False
    for mod in backbone.modules():
        if isinstance(mod, LoRALinear):
            mod.lora_A.requires_grad = True
            mod.lora_B.requires_grad = True

    model = ContrastiveHead(backbone, proj_dim=args.proj_dim).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {n_train:,} / {n_all:,} ({100.0 * n_train / max(n_all, 1):.2f}%)")

    ds = TwoViewPCBA(paths, img_size=args.img_size)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device == "cuda"),
        drop_last=True,
    )
    if len(loader) == 0:
        raise SystemExit(
            f"Not enough images for batch_size={args.batch_size} with drop_last. "
            "Add more images or lower --batch-size."
        )

    optim = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(loader)
    warmup = max(1, int(0.05 * total_steps))

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * step / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * t))

    log = {
        "data_dir": str(data_dir),
        "n_images": len(paths),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "lora_layers": wrapped,
        "history": [],
    }

    global_step = 0
    model.train()
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        losses = []
        for v1, v2 in loader:
            v1 = v1.to(device, non_blocking=True)
            v2 = v2.to(device, non_blocking=True)
            lr = lr_at(global_step)
            for g in optim.param_groups:
                g["lr"] = lr

            z1, z2 = model(v1, v2)
            loss = nt_xent(z1, z2, temperature=args.temperature)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optim.step()

            losses.append(float(loss.item()))
            global_step += 1

        mean_loss = sum(losses) / len(losses)
        entry = {"epoch": epoch, "loss": mean_loss, "lr": lr_at(global_step - 1)}
        log["history"].append(entry)
        print(f"epoch {epoch:03d}/{args.epochs}  loss={mean_loss:.4f}  lr={entry['lr']:.2e}")

        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(
                {
                    "lora": lora_state_dict(backbone),
                    "projector": model.projector.state_dict(),
                    "meta": {
                        "base_weights": str(Path(args.weights).resolve()),
                        "lora_rank": args.lora_rank,
                        "lora_alpha": args.lora_alpha,
                        "lora_layers": wrapped,
                        "img_size": args.img_size,
                        "epoch": epoch,
                    },
                },
                out_dir / "lora.pt",
            )

    # Merge LoRA into full backbone weights for drop-in --weights
    backbone_cpu = merge_lora_into_linear(backbone.cpu()).eval()
    merged_path = out_dir / "dinov3_vits16_pcba_lora_merged.pth"
    torch.save(backbone_cpu.state_dict(), merged_path)

    log["elapsed_sec"] = round(time.time() - t0, 1)
    log["merged_weights"] = str(merged_path)
    log["lora_checkpoint"] = str(out_dir / "lora.pt")
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    print("Done.")
    print(f"  LoRA adapter : {out_dir / 'lora.pt'}")
    print(f"  Merged weights (use with --weights): {merged_path}")
    print()
    print("Example inference:")
    print(
        f"  python3 run_zip_anomalydino.py data/YOUR.zip "
        f"--weights {merged_path} --threshold 0.3 --dilate 0"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="LoRA unsupervised fine-tune DINOv3 ViT-S on a PCBA image folder."
    )
    p.add_argument(
        "data_dir",
        type=Path,
        help="Folder of PCBA images (gold/good boards). png/jpg/…",
    )
    p.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=ROOT / "runs" / "dinov3_lora_pcba",
        help="Where to save lora.pt and merged weights",
    )
    p.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="Base DINOv3 ViT-S .pth",
    )
    p.add_argument(
        "--recursive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Scan subfolders for images (default: on). Use --no-recursive for flat folder only.",
    )
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--img-size", type=int, default=336, help="Square crop size for SSL")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--proj-dim", type=int, default=256)
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--verbose", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()

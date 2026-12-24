"""训练 / 继续训练。命令示例见 README.md。"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import TrainSlices, cases, check_splits
from engine import get_device, load_checkpoint, loss_fn, run_cases, save_checkpoint
from model import HarDNetMed


def pack_cpu(samples):
    """多进程时仅传输普通 NumPy 数组，避免依赖 PyTorch 共享内存句柄。"""
    return torch.stack(samples).numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/exp"))
    p.add_argument("--epochs", type=int, default=60, help="总轮数，包括已完成的轮次")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--channels", type=int, default=1)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--norm", choices=["percentile", "window", "zscore"], default="percentile")
    p.add_argument("--window", nargs=2, type=float, metavar=("CENTER", "WIDTH"))
    p.add_argument("--no-flip", action="store_true")
    p.add_argument("--pure-hva", action="store_true", help="关闭跳接中的局部残差")
    p.add_argument("--amp", action="store_true", help="CUDA 混合精度")
    p.add_argument("--resume", action="store_true", help="从 out 下 last.pt 恢复")
    a = p.parse_args()
    if min(a.epochs, a.batch, a.channels, a.lr) <= 0 or a.workers < 0 or a.size < 32:
        p.error("请检查 epochs/batch/channels/lr/workers，size 至少为 32")
    if (a.norm == "window") != bool(a.window) or (a.window and a.window[1] <= 0):
        p.error("窗变换同时指定 --norm window --window 窗位 正窗宽")
    train, val = cases(a.data / "train"), cases(a.data / "val")
    check_splits(train, val)
    if (a.data / "test" / "images").is_dir():
        check_splits(train, val, cases(a.data / "test" / "images", labeled=False))
    device = get_device(a.device)
    if a.amp and device.type != "cuda":
        p.error("--amp 仅用于 CUDA")
    a.out.mkdir(exist_ok=True, parents=True)
    last, best_path = a.out / "last.pt", a.out / "best.pt"
    history = a.out / "train.jsonl"
    torch.manual_seed(a.seed)
    start, best = 1, -1.0
    if a.resume:
        if not (last.exists() and best_path.exists()):
            p.error("续训目录必须包含 last.pt 和 best.pt")
        model, saved = load_checkpoint(last, device)
        cfg, args = saved["data_args"], saved["model_args"]
        start, best = saved["epoch"] + 1, saved["best"]
        a.seed, a.no_flip = saved["seed"], saved["no_flip"]
        if start > a.epochs:
            p.error("--epochs 应大于已完成的总轮数")
    else:
        if last.exists() or best_path.exists() or history.exists():
            p.error("输出目录已有训练结果，请指定新目录或使用 --resume")
        cfg = dict(size=a.size, channels=a.channels, norm=a.norm, window=a.window)
        args = dict(in_channels=a.channels, width=a.width, local=not a.pure_hva)
        model = HarDNetMed(**args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=True) if a.amp else None
    if a.resume:
        optimizer.load_state_dict(saved["optimizer"])
        if scaler and saved["scaler"]:
            scaler.load_state_dict(saved["scaler"])
        del saved
    loader = DataLoader(TrainSlices(train, cfg, not a.no_flip), batch_size=a.batch,
                        num_workers=a.workers, collate_fn=pack_cpu if a.workers else None,
                        pin_memory=device.type == "cuda" and a.workers == 0)
    print(device, args, cfg, "train/val files", len(train), len(val), flush=True)
    for epoch in range(start, a.epochs + 1):
        seed = a.seed + epoch
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        model.train()
        total = n = 0
        for sample in loader:
            sample = torch.as_tensor(sample).to(device, non_blocking=True)
            x, y, valid = sample[:, :-2], sample[:, -2:-1], sample[:, -1:]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=a.amp):
                logits = model(x)
            loss = loss_fn(logits, y, valid)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"第 {epoch} 轮损失非有限")
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total += loss.item() * len(sample)
            n += len(sample)
        if not n:
            raise RuntimeError("未载入训练切片，请检查数据或将 --workers 设为 0")
        metrics = run_cases(model, val, cfg, device, a.batch)
        score = metrics["macro"]["dice"]
        info = dict(epoch=epoch, loss=total/n, val_dice=score,
                    val_positive_dice=metrics["positive_dice"], val_iou=metrics["macro"]["iou"])
        print(json.dumps(info), flush=True)
        state = dict(epoch=epoch, best=max(score, best), model=model.state_dict(),
                     model_args=args, data_args=cfg, seed=a.seed, no_flip=a.no_flip)
        if score > best:
            best = score
            save_checkpoint(state, best_path)
        state.update(optimizer=optimizer.state_dict(), scaler=scaler.state_dict() if scaler else None)
        save_checkpoint(state, last)
        with history.open("a", encoding="utf-8") as f:
            f.write(json.dumps(info) + "\n")


if __name__ == "__main__":
    main()

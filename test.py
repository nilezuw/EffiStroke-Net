"""有标注的测试和无标注目录预测。"""
import argparse
import json
from pathlib import Path

from data import cases, check_splits
from engine import get_device, load_checkpoint, run_cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", type=Path, help="包含 test/images 与 test/masks 的根目录")
    src.add_argument("--images", type=Path, help="无标签预测，直接提供影像目录")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("predictions"))
    p.add_argument("--device", default="auto")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--save-prob", action="store_true")
    a = p.parse_args()
    if a.batch < 1 or not 0 < a.threshold < 1:
        p.error("batch 需大于 0，threshold 需在 0 和 1 之间")
    if a.out.exists() and any(a.out.iterdir()):
        p.error("请用空的输出目录，以免新旧预测混在一起或覆盖输入")
    if a.images:
        items = cases(a.images, labeled=False)
    else:
        items = cases(a.data / "test")
        others = [cases(a.data / s / "images", labeled=False)
                  for s in ("train", "val") if (a.data / s / "images").is_dir()]
        check_splits(items, *others)
    device = get_device(a.device)
    net, state = load_checkpoint(a.weights, device)
    cfg, epoch = state["data_args"], state["epoch"]
    del state
    print("Using epoch", epoch, cfg)
    report = run_cases(net, items, cfg, device, a.batch, a.threshold, a.out, a.save_prob)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

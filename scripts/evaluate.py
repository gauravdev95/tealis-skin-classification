#!/usr/bin/env python
"""Evaluate a trained checkpoint on the test set.

Usage:
    python scripts/evaluate.py --checkpoint experiments/runs/<run>/best.pt \
        --model efficientnet_b4

Run from the project root.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT, load_config
from src.data import HAM10000Dataset, build_eval_transform
from src.evaluation import compute_metrics
from src.models import build_model
from src.utils.logger import get_logger, setup_logging
from src.utils.reproducibility import get_device

log = get_logger("trustskin.eval.main")


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a TrustSkin AI checkpoint.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model", default="resnet50",
                   choices=["resnet50", "efficientnet_b4"])
    p.add_argument("--split", default="test", choices=["test", "val", "train"])
    p.add_argument("--batch-size", type=int, default=32)
    return p.parse_args()


@torch.no_grad()
def evaluate(args):
    setup_logging()
    dataset_cfg = load_config("dataset")
    device = get_device(torch)
    class_names = dataset_cfg["dataset"]["class_names"]

    model = build_model(args.model, num_classes=len(class_names), pretrained=False)
    ckpt = torch.load(args.checkpoint, map_location=device)
    state = ckpt.get("model_state", ckpt)   # accept a bare state dict too
    model.load_state_dict(state)
    model.to(device).eval()
    log.info(f"Loaded checkpoint (epoch {ckpt.get('epoch', '?')})")

    splits = PROJECT_ROOT / dataset_cfg["paths"]["splits_dir"]
    ds = HAM10000Dataset(splits / f"{args.split}.csv", class_names,
                         transform=build_eval_transform(dataset_cfg))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)
    log.info(f"Evaluating '{args.split}' ({len(ds)} samples)")

    all_logits, all_labels = [], []
    for images, labels, _ids in loader:
        all_logits.append(model(images.to(device)).cpu())
        all_labels.append(labels)

    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()
    metrics = compute_metrics(logits, labels, class_names)

    print("\n" + "=" * 56)
    print(f"EVALUATION -- {args.model} on '{args.split}'")
    print("=" * 56)
    print(f"  Accuracy:    {metrics['accuracy']:.4f}")
    print(f"  Macro F1:    {metrics['macro_f1']:.4f}")
    print(f"  Weighted F1: {metrics['weighted_f1']:.4f}")
    print("-" * 56)
    print(f"  {'class':>8s} {'prec':>7s} {'rec':>7s} {'f1':>7s}")
    for i, name in enumerate(class_names):
        print(f"  {name:>8s} {metrics['per_class_precision'][i]:7.3f} "
              f"{metrics['per_class_recall'][i]:7.3f} "
              f"{metrics['per_class_f1'][i]:7.3f}")
    print("=" * 56)

    out_dir = Path(args.checkpoint).parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.split}_metrics.json").write_text(
        json.dumps({k: v for k, v in metrics.items() if k != "class_report"},
                   indent=2, default=float),
        encoding="utf-8")
    log.info(f"Metrics saved to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(evaluate(parse_args()))

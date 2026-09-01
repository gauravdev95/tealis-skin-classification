#!/usr/bin/env python
"""Train a single model.

Usage:
    python scripts/train.py --model resnet50 --run baseline
    python scripts/train.py --model efficientnet_b4 --epochs 40 --seed 1

Run from the project root.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT, load_config
from src.data import HAM10000Dataset, build_eval_transform, build_train_transform
from src.models import build_model
from src.training import (Trainer, build_criterion, build_optimizer,
                          build_scheduler)
from src.utils.logger import get_logger, setup_logging
from src.utils.reproducibility import get_device, set_seed

log = get_logger("trustskin.train.main")


def parse_args():
    p = argparse.ArgumentParser(description="Train a TrustSkin AI model.")
    p.add_argument("--model", default="resnet50",
                   choices=["resnet50", "efficientnet_b4"])
    p.add_argument("--run-name", default=None, help="Subfolder for this run.")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--dropout", type=float, default=0.0,
                   help="Head dropout prob (for MC Dropout later).")
    p.add_argument("--pretrained", action="store_true", default=True)
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    p.add_argument("--validate-only", action="store_true",
                   help="One validation pass with random weights (sanity).")
    return p.parse_args()


def main():
    args = parse_args()
    setup_logging()

    dataset_cfg = load_config("dataset")
    train_cfg = load_config("training")
    seed = args.seed if args.seed is not None else dataset_cfg.get("seed", 42)
    set_seed(seed, torch_module=torch)
    device = get_device(torch)
    log.info(f"Device: {device} | model: {args.model} | seed: {seed}")

    # Output dir for this run.
    run_name = args.run_name or "default"
    run_dir = PROJECT_ROOT / "experiments" / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Data.
    batch_size = args.batch_size or train_cfg.get("training", {}).get("batch_size", 32)
    num_workers = train_cfg.get("training", {}).get("num_workers", 4)
    pin_memory = train_cfg.get("training", {}).get("pin_memory", True)

    class_names = dataset_cfg["dataset"]["class_names"]
    splits = PROJECT_ROOT / dataset_cfg["paths"]["splits_dir"]

    train_ds = HAM10000Dataset(splits / "train.csv", class_names,
                               transform=build_train_transform(dataset_cfg))
    val_ds = HAM10000Dataset(splits / "val.csv", class_names,
                             transform=build_eval_transform(dataset_cfg))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory)
    log.info(f"Train: {len(train_ds)} | Val: {len(val_ds)} | batch={batch_size}")

    # Model, loss, optimizer.
    model = build_model(args.model, num_classes=len(class_names),
                        pretrained=args.pretrained, dropout=args.dropout)
    log.info(f"{args.model} ({sum(p.numel() for p in model.parameters()):,} params)")

    weights_path = (PROJECT_ROOT / dataset_cfg["paths"]["processed_dir"]
                    / "class_weights.json")
    criterion = build_criterion(train_cfg, weights_path=str(weights_path),
                                device=device)
    optimizer = build_optimizer(model, train_cfg, device=device)

    epochs = args.epochs or train_cfg.get("training", {}).get("epochs", 30)
    scheduler = build_scheduler(optimizer, train_cfg,
                                steps_per_epoch=len(train_loader),
                                total_epochs=epochs)

    trainer = Trainer(model, train_loader, val_loader, criterion, optimizer,
                      train_cfg, class_names=class_names, device=device,
                      scheduler=scheduler, run_dir=run_dir)

    if args.validate_only:
        log.info("Sanity validation with random weights...")
        m = trainer.validate()
        log.info(f"Sanity: loss={m['loss']:.3f} macro_f1={m['macro_f1']:.3f}")
        return 0

    summary = trainer.fit(epochs=epochs)
    log.info(f"Training complete. Best macro-F1: {summary['best_val_macro_f1']:.4f}")
    log.info(f"Run directory: {run_dir}")

    (run_dir / "run_meta.json").write_text(
        json.dumps({
            "model": args.model,
            "seed": seed,
            "epochs": epochs,
            "run_name": run_name,
            "device": device,
            "best_val_macro_f1": summary["best_val_macro_f1"],
            "configs": {"dataset": str(dataset_cfg["_config_path"]),
                        "training": str(train_cfg["_config_path"])},
        }, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Training loop with validation, early stopping and checkpointing.

Kept as a plain class (no training framework) so it is easy to follow and
tweak. It moves the model to a GPU if there is one, optionally uses AMP (only
matters on GPU), tracks macro-F1 on the validation set, saves the best
checkpoint, and stops early when there is no improvement.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.evaluation.evaluator import compute_metrics
from src.utils.logger import get_logger

log = get_logger("trustskin.train")


class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer,
                 cfg, class_names=None, device="cpu", scheduler=None,
                 run_dir=None, weights_path=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.cfg = cfg
        self.class_names = class_names
        self.device = device
        self.scheduler = scheduler
        self.run_dir = Path(run_dir) if run_dir else None

        train_cfg = cfg.get("training", {})
        self.amp = bool(train_cfg.get("amp", True)) and device != "cpu"
        self.grad_clip = float(train_cfg.get("gradient_clip", 0.0))
        self.log_interval = int(train_cfg.get("log_interval", 20))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)

        self.best_metric = -float("inf")
        self.history = []

    def to_device(self):
        self.model.to(self.device)
        self.model.train()

    # ------------------------------------------------------------------
    def train_epoch(self, epoch):
        self.model.train()
        running_loss, n_seen = 0.0, 0
        all_logits, all_labels = [], []

        t0 = time.time()
        pbar = tqdm(self.train_loader, desc=f"Train ep {epoch + 1}", leave=False)
        for step, (images, labels, _ids) in enumerate(pbar):
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device, enabled=self.amp):
                logits = self.model(images)
                loss = self.criterion(logits, labels)

            if self.amp:
                self.scaler.scale(loss).backward()
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                   self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                   self.grad_clip)
                self.optimizer.step()

            bs = images.size(0)
            running_loss += loss.item() * bs
            n_seen += bs
            all_logits.append(logits.detach().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())

            pbar.set_postfix(loss=loss.item())
            if (step + 1) % self.log_interval == 0:
                log.info(f"  ep {epoch + 1} step {step + 1}: loss={loss.item():.4f}")

        if self.scheduler is not None and not isinstance(
            self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
        ):
            self.scheduler.step()

        logits = np.concatenate(all_logits, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        metrics = compute_metrics(logits, labels, self.class_names)
        metrics["loss"] = running_loss / max(n_seen, 1)
        metrics["epoch_time_s"] = time.time() - t0
        return metrics

    # ------------------------------------------------------------------
    @torch.no_grad()
    def validate(self):
        self.model.eval()
        all_logits, all_labels = [], []
        running_loss, n_seen = 0.0, 0

        pbar = tqdm(self.val_loader, desc="Validate", leave=False)
        for images, labels, _ids in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            with torch.autocast(device_type=self.device, enabled=self.amp):
                logits = self.model(images)
                loss = self.criterion(logits, labels)

            bs = images.size(0)
            running_loss += loss.item() * bs
            n_seen += bs
            all_logits.append(logits.detach().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())

        logits = np.concatenate(all_logits, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        metrics = compute_metrics(logits, labels, self.class_names)
        metrics["loss"] = running_loss / max(n_seen, 1)
        return metrics

    # ------------------------------------------------------------------
    def _checkpoint(self, epoch, val_metrics, is_best):
        if self.run_dir is None:
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        fname = "best.pt" if is_best else f"epoch_{epoch + 1}.pt"
        state = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict() if self.scheduler else None,
            "best_val_metric": self.best_metric,
            "val_metrics": val_metrics,
        }
        torch.save(state, self.run_dir / fname)
        log.info(f"  Checkpoint saved: {self.run_dir / fname}")

    # ------------------------------------------------------------------
    def fit(self, epochs=None):
        epochs = epochs or self.cfg.get("training", {}).get("epochs", 30)
        self.to_device()

        es_cfg = self.cfg.get("early_stopping", {})
        patience = int(es_cfg.get("patience", 7)) if es_cfg.get("enabled", True) else -1
        min_delta = float(es_cfg.get("min_delta", 1e-4))
        metric_key = es_cfg.get("metric", "val_macro_f1")
        no_improve = 0

        log.info(f"Training on '{self.device}' for {epochs} epochs "
                 f"(amp={'on' if self.amp else 'off'})")

        for epoch in range(epochs):
            train_m = self.train_epoch(epoch)
            val_m = self.validate()

            merged = {"epoch": epoch + 1}
            merged.update({"train_" + k: v for k, v in train_m.items()})
            merged.update({"val_" + k: v for k, v in val_m.items()})
            self.history.append(merged)

            value = val_m.get("macro_f1", train_m.get("macro_f1", 0.0))
            log.info(
                f"  ep {epoch + 1} | train_loss={train_m['loss']:.4f} "
                f"val_loss={val_m['loss']:.4f} | "
                f"train_macro_f1={train_m['macro_f1']:.4f} "
                f"val_macro_f1={val_m['macro_f1']:.4f} | "
                f"val_acc={val_m['accuracy']:.4f}"
            )

            is_best = value > self.best_metric + min_delta
            if is_best:
                self.best_metric = value
                no_improve = 0
            else:
                no_improve += 1

            self._checkpoint(epoch, val_m, is_best=is_best)

            if 0 < patience <= no_improve:
                log.info(f"Early stopping at epoch {epoch + 1} "
                         f"(no improvement for {patience})")
                break

        if self.run_dir is not None:
            self._save_history()
        return {"best_" + metric_key: self.best_metric, "history": self.history}

    def _save_history(self):
        if self.run_dir is None:
            return
        clean = json.loads(json.dumps(self.history, default=float))
        (self.run_dir / "history.json").write_text(
            json.dumps(clean, indent=2), encoding="utf-8"
        )

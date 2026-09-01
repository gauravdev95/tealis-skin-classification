#!/usr/bin/env python
"""Predict one image and run the trust pipeline.

Runs a trained model on a single image and reports the calibrated prediction,
uncertainty, a Grad-CAM++ heatmap, and a combined trust level.

Usage:
    python scripts/predict.py --checkpoint experiments/runs/<run>/best.pt \
        --image path/to/lesion.jpg --model resnet50

Run from the project root.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data import build_eval_transform
from src.models import build_model, get_feature_extractor
from src.trustworthiness.calibration import TemperatureScaler
from src.trustworthiness.explanation import GradCAMPlusPlus, save_heatmap
from src.trustworthiness.trust_indicator import trust_level
from src.trustworthiness.uncertainty import run_mc_dropout
from src.utils.logger import get_logger, setup_logging
from src.utils.reproducibility import get_device

log = get_logger("trustskin.predict.main")


def parse_args():
    p = argparse.ArgumentParser(description="Predict + trust analysis for one image.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True, help="Path to a skin lesion image.")
    p.add_argument("--model", default="resnet50",
                   choices=["resnet50", "efficientnet_b4"])
    p.add_argument("--temperature", type=float, default=None,
                   help="Override fitted temperature (default 1.0 = uncalibrated).")
    return p.parse_args()


def load_temperature(trust_cfg, checkpoint_dir):
    """Load a saved temperature.txt if present, else default to 1.0."""
    files = list(checkpoint_dir.rglob("temperature.txt"))
    if files:
        return float(files[0].read_text().strip())
    return 1.0


def main():
    args = parse_args()
    setup_logging()
    device = get_device(torch)
    dataset_cfg = load_config("dataset")
    trust_cfg = load_config("trust")
    class_names = dataset_cfg["dataset"]["class_names"]

    # Model.
    model = build_model(args.model, num_classes=len(class_names), pretrained=False)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state.get("model_state", state))
    model.to(device).eval()
    log.info(f"Loaded model: {args.model}")

    # Load + preprocess the image.
    image = Image.open(args.image).convert("RGB")
    tensor = build_eval_transform(dataset_cfg)(image).unsqueeze(0).to(device)
    tensor.requires_grad_(True)

    checkpoint_dir = Path(args.checkpoint).parent
    t = args.temperature if args.temperature is not None else load_temperature(
        trust_cfg, checkpoint_dir)
    scaler = TemperatureScaler(trust_cfg, device=device)
    scaler.temperature.data.fill_(t)

    # 1) Base prediction.
    with torch.no_grad():
        probs = F.softmax(model(tensor) / t, dim=1)
    conf, pred = probs.max(dim=1)
    conf, pred_idx = float(conf.item()), int(pred.item())
    log.info(f"Prediction: {class_names[pred_idx]} (conf {conf:.3f})")

    # 2) Uncertainty via MC dropout.
    mc = run_mc_dropout(model, tensor.detach(), n_forward_passes=50,
                        temperature=t, device=device)
    entropy = float(mc["predictive_entropy"][0])
    log.info(f"Predictive entropy: {entropy:.3f}")

    # 3) Grad-CAM++ heatmap, overlaid on the denormalised image.
    cam = GradCAMPlusPlus(model, get_feature_extractor(model, args.model))
    saliency = cam(tensor, target_class=pred_idx)
    cam.remove()

    img_np = tensor.detach().squeeze(0).permute(1, 2, 0).cpu().numpy()
    mean = np.array(dataset_cfg["preprocessing"]["mean"])
    std = np.array(dataset_cfg["preprocessing"]["std"])
    img_denorm = np.clip(img_np * std + mean, 0, 1)

    heat_path = checkpoint_dir / "heatmaps" / f"{Path(args.image).stem}_campp.png"
    save_heatmap(saliency.squeeze().cpu().numpy(), heat_path, image=img_denorm)

    # 4) Trust level.
    level = trust_level(conf, entropy, trust_cfg)
    unc = "high" if entropy >= 0.5 else ("medium" if entropy > 0.3 else "low")

    result = {
        "image": str(args.image),
        "prediction": class_names[pred_idx],
        "class_idx": pred_idx,
        "confidence": round(conf, 4),
        "predictive_entropy": round(entropy, 4),
        "uncertainty": unc,
        "top_probs": {class_names[i]: round(float(p), 4)
                      for i, p in enumerate(probs[0].cpu().numpy())},
        "trust_level": level,
        "temperature": round(t, 4),
        "heatmap": str(heat_path),
    }

    print("\n" + "=" * 56)
    print("PREDICTION")
    print("=" * 56)
    print(f"  Image:      {result['image']}")
    print(f"  Prediction: {result['prediction']}")
    print(f"  Confidence: {result['confidence']:.3f}")
    print(f"  Uncertainty:{result['uncertainty']} (entropy {result['predictive_entropy']:.3f})")
    print(f"  Trust:      {result['trust_level']}")
    print(f"  Heatmap:    {result['heatmap']}")
    print("=" * 56)

    (checkpoint_dir / "predictions").mkdir(parents=True, exist_ok=True)
    out = checkpoint_dir / "predictions" / f"{Path(args.image).stem}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    log.info(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

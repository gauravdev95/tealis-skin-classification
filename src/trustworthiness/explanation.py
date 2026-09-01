"""Grad-CAM++ visual explanations.

Grad-CAM++ produces a heatmap over the image showing which regions drove the
class prediction. For a medical model this answers: did it look at the lesion
itself, or at hair, ruler markings or background?

This registers forward/backward hooks on the target feature module, computes
the channel weights, upsamples the saliency map, and overlays it on the image.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.utils.logger import get_logger

log = get_logger("trustskin.explain")

_EPS = 1e-7


class GradCAMPlusPlus:
    """Saliency map for a single input using Grad-CAM++."""

    def __init__(self, model, feature_module):
        self.model = model
        self.feature_module = feature_module
        self.activations = None
        self.gradients = None
        self._f_hook = feature_module.register_forward_hook(self._forward_hook)
        self._b_hook = feature_module.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def _compute_saliency(self):
        A = self.activations                      # (1, C, H, W)
        grad = F.relu(self.gradients)             # keep positive gradients

        grad_pow2 = grad ** 2
        grad_pow3 = grad ** 3
        # alpha = g^2 / (2*g^2 + sum_ab (A * g^3)), summed over spatial dims.
        denom = 2.0 * grad_pow2 + (A * grad_pow3).sum(dim=(2, 3), keepdim=True)
        alpha = grad_pow2 / (denom + _EPS)

        # W_k = sum_ij alpha * ReLU(grad)
        weights = (alpha * grad).sum(dim=(2, 3), keepdim=True)

        saliency = F.relu((weights * A).sum(dim=1, keepdim=True))  # (1, 1, H, W)
        return saliency.squeeze(0)                # (1, H, W)

    def __call__(self, input_tensor, target_class=None):
        """Input should be a normalised (1, C, H, W) tensor. Returns (1, H, W)."""
        self.model.eval()
        self.model.zero_grad()

        out = self.model(input_tensor)
        if target_class is None:
            target_class = int(out.argmax(dim=1).item())

        one_hot = torch.zeros_like(out)
        one_hot[0, target_class] = 1.0
        out.backward(gradient=one_hot)

        saliency = self._compute_saliency()

        # Upsample to input resolution and normalise to [0, 1].
        _, _, H, W = input_tensor.shape
        saliency = F.interpolate(
            saliency.unsqueeze(0), size=(H, W), mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        s_min, s_max = saliency.min(), saliency.max()
        if (s_max - s_min) > _EPS:
            saliency = (saliency - s_min) / (s_max - s_min)
        return saliency

    def remove(self):
        self._f_hook.remove()
        self._b_hook.remove()


def overlay_heatmap(image, saliency, colormap="jet", alpha=0.5):
    """Blend a normalised image with a 2-D saliency map -> HxWx3 uint8."""
    from matplotlib import cm

    if image.max() > 1.0:
        image = image.astype(np.float32) / 255.0
    heat = cm.get_cmap(colormap)(saliency)[..., :3]       # (H, W, 3)
    blended = (1 - alpha) * image[..., :3] + alpha * heat
    return (blended * 255.0).clip(0, 255).astype(np.uint8)


def save_heatmap(saliency, out_path, image=None, colormap="jet"):
    """Save a saliency map, optionally overlaid on the image."""
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if image is not None:
        plt.imsave(out_path, overlay_heatmap(image, saliency, colormap=colormap))
    else:
        plt.imsave(out_path, saliency, cmap=colormap)
    log.info(f"Heatmap saved: {out_path}")
    return out_path

"""Load a checkpoint and score single images."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import build_transforms
from .gradcam import GradCAM, overlay_cam
from .model import build_model, gradcam_layer


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


def predict_image(model, ckpt: dict, img: Image.Image, device="cpu", with_cam: bool = False):
    """Return (P(real), verdict, optional Grad-CAM overlay as RGB uint8)."""
    size = ckpt["img_size"]
    thr = ckpt["threshold"]
    img = img.convert("RGB")
    x = build_transforms(size, train=False)(img).unsqueeze(0).to(device)
    cam_img = None
    if with_cam:
        cam_obj = GradCAM(model, gradcam_layer(model, ckpt["model_name"]))
        cam, score = cam_obj(x)
        cam_obj.remove()
        base = np.asarray(img.resize((size, size)))
        cam_img = overlay_cam(base, cam)
    else:
        with torch.no_grad():
            score = float(torch.sigmoid(model(x).squeeze()).item())
    verdict = "real" if score >= thr else "spoof"
    return score, verdict, cam_img

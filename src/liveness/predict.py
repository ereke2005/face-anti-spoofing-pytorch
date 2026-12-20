"""CLI: score one image.   python -m liveness.predict --ckpt runs/exp/best.pt --image face.jpg"""
from __future__ import annotations

import argparse

import torch
from PIL import Image

from .face import crop_face
from .inference import load_checkpoint, predict_image


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--no-crop", action="store_true", help="skip face detection/cropping")
    p.add_argument("--cam", default=None, help="save a Grad-CAM overlay to this path")
    a = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_checkpoint(a.ckpt, device)
    img = Image.open(a.image).convert("RGB")
    if not a.no_crop:
        img, box = crop_face(img)
        if box is None:
            print("Warning: no face detected, using the full image.")
    score, verdict, cam = predict_image(model, ckpt, img, device, with_cam=a.cam is not None)
    print(f"P(real) = {score:.4f} | threshold = {ckpt['threshold']:.4f} | verdict: {verdict.upper()}")
    if a.cam:
        Image.fromarray(cam).save(a.cam)
        print(f"Grad-CAM saved to {a.cam}")


if __name__ == "__main__":
    main()

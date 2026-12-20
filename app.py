"""Gradio demo.   python app.py --ckpt runs/resnet18/best.pt"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import gradio as gr  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from liveness.face import crop_face  # noqa: E402
from liveness.inference import load_checkpoint, predict_image  # noqa: E402


def build_demo(ckpt_path: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_checkpoint(ckpt_path, device)

    def run(image):
        if image is None:
            return None, None
        face, box = crop_face(Image.fromarray(image))
        score, verdict, cam = predict_image(model, ckpt, face, device, with_cam=True)
        label = {"real": score, "spoof": 1.0 - score}
        return label, cam

    return gr.Interface(
        fn=run,
        inputs=gr.Image(type="numpy", sources=["upload", "webcam"], label="Face image"),
        outputs=[gr.Label(label="Prediction"), gr.Image(label="Grad-CAM (areas driving the score)")],
        title="Face anti-spoofing (liveness) demo",
        description="Research demo, not a production security system. See the README for limitations.",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build_demo(a.ckpt).launch(share=a.share)

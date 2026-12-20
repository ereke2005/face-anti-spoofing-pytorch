import json

import numpy as np
import torch
from PIL import Image

from liveness import evaluate, train
from liveness.gradcam import GradCAM
from liveness.inference import load_checkpoint, predict_image
from liveness.metrics import apcer_bpcer, compute_metrics, eer_and_threshold
from liveness.model import SUPPORTED, build_model, gradcam_layer
from make_synthetic_data import generate


def test_metrics_known_values():
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.6, 0.3, 0.9, 0.8, 0.4, 0.7])
    apcer, bpcer = apcer_bpcer(labels, scores, 0.5)
    assert apcer == 0.25  # one attack (0.6) accepted out of 4
    assert bpcer == 0.25  # one real (0.4) rejected out of 4
    m = compute_metrics(labels, scores, 0.5)
    assert m["acer"] == 0.25
    assert 0.0 <= eer_and_threshold(labels, scores)[0] <= 0.5


def test_perfect_separation():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    m = compute_metrics(labels, scores, 0.5)
    assert m["auc"] == 1.0 and m["eer"] == 0.0 and m["acer"] == 0.0


def test_models_forward_and_gradcam_layer():
    for name in SUPPORTED:
        model = build_model(name, pretrained=False).eval()
        out = model(torch.randn(2, 3, 64, 64))
        assert out.shape == (2, 1)
        assert gradcam_layer(model, name) is not None


def test_end_to_end(tmp_path):
    data, run = tmp_path / "data", tmp_path / "run"
    generate(data, n=24, seed=1, size=64)
    train.main(["--data-dir", str(data), "--out-dir", str(run), "--model", "mobilenet_v3_small",
                "--epochs", "2", "--batch-size", "8", "--img-size", "64", "--num-workers", "0",
                "--no-pretrained"])
    assert (run / "best.pt").exists()
    evaluate.main(["--data-dir", str(data), "--ckpt", str(run / "best.pt"), "--num-workers", "0"])
    metrics = json.loads((run / "metrics_test.json").read_text())
    assert 0.0 <= metrics["auc"] <= 1.0

    model, ckpt = load_checkpoint(run / "best.pt", "cpu")
    img = Image.open(next((data / "test" / "real").glob("*.png")))
    score, verdict, cam = predict_image(model, ckpt, img, "cpu", with_cam=True)
    assert 0.0 <= score <= 1.0 and verdict in ("real", "spoof")
    assert cam.shape == (64, 64, 3)

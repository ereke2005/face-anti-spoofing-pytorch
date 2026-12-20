# Face Anti-Spoofing (Liveness Detection) with PyTorch

![CI](https://github.com/ereke2005/face-anti-spoofing-pytorch/actions/workflows/ci.yml/badge.svg)

A face recognition system is only as trustworthy as its ability to tell a **live person** from a **printed photo, a replayed video or a screen**. This project trains a CNN for **presentation attack detection (PAD)**, evaluates it with the **ISO/IEC 30107-3** error rates (APCER, BPCER, ACER), explains its decisions with **Grad-CAM**, and ships a small web demo.

> Status: the full pipeline is implemented and unit/smoke tested on synthetic data. Real-dataset results are to be added in the *Results* section after training (see below).

## Why it matters

Biometric authentication (mobile unlock, remote KYC, mobile money) is a target for spoofing attacks. A model that is accurate on the data it was trained on but fails on a new camera, new lighting or a new attack type gives a false sense of security. That is why this repo reports **error rates per class** and encourages **cross-dataset evaluation**, not only accuracy.

## Task and metrics

Binary classification: **real (bona fide) = 1**, **spoof (attack) = 0**. The model outputs `P(real)`.

| Metric | Meaning |
|---|---|
| APCER | share of attacks wrongly accepted as real |
| BPCER | share of real faces wrongly rejected |
| ACER | (APCER + BPCER) / 2 |
| EER | point where APCER = BPCER |
| AUC | threshold-independent ranking quality |

The decision threshold is selected **on the validation set** (EER point) and then frozen for the test set. The test EER is also printed but uses an "oracle" threshold, so it must not be reported as the deployable result.

## Datasets

The code works with any dataset arranged as `data/{train,val,test}/{real,spoof}/*.jpg`. Public academic options (access usually requires a request form; none is redistributed here):

- **CASIA-FASD**, Zhang et al., ICB 2012. Print, cut-photo and video-replay attacks.
- **Replay-Attack**, Chingovska, Anjos, Marcel (Idiap), BIOSIG 2012. Print and replay attacks under two lighting conditions.
- **OULU-NPU**, Boulkenafet et al., IEEE FG 2017. Mobile-phone captures with several protocols (illumination, attack, camera).

**Important:** split by **subject**, never by frame. Frames of the same person in train and test inflate the results (data leakage). Follow each dataset's official protocol and hold out some training subjects for validation.

### Kaggle "anti-spoofing" dataset (CSV + folders)

A Kaggle dataset named *anti-spoofing* has one CSV (`anti-spoofing.csv`) and the folders `live_selfie`, `live_video`, `cut-out printouts`, `printouts` and `replay`. `live_*` is treated as **real**, the three others as **spoof** (print, cut-out print, screen replay). Check the dataset page for its licence and citation before reuse.

```bash
python scripts/prepare_kaggle_antispoofing.py --root /kaggle/input/anti-spoofing --output data
```

The script crops faces, resizes every crop to the same size, and splits **by person** (the id before `--` in the file names), so no person appears in two splits. A random frame-level split would put near-identical frames of the same video in train and test and report overestimated scores. Use `--exclude-selfies` to run an ablation where the real class also comes only from video frames, which removes a possible "photo vs video frame" shortcut. A ready-to-run Kaggle notebook is in `notebooks/kaggle_train.ipynb`.

### Data preparation (video datasets)

```bash
# arrange videos as data_raw/{train,val,test}/{real,spoof}/*.avi|mp4
python scripts/extract_frames.py --input data_raw --output data --every 10 --max-per-video 30
```

Frames are sampled, faces are detected (OpenCV Haar cascade) and cropped with a margin. Haar detection is simple and misses hard poses; swap in a stronger detector for serious work.

## Quickstart

```bash
git clone https://github.com/ereke2005/face-anti-spoofing-pytorch.git
cd face-anti-spoofing-pytorch
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# 1) Check that everything works (synthetic data, meaningless as science)
pytest -q
python scripts/make_synthetic_data.py --out data_synth --n 60
python -m liveness.train --data-dir data_synth --out-dir runs/smoke --model mobilenet_v3_small \
    --epochs 3 --img-size 96 --no-pretrained

# 2) Real training (use a GPU: see notebooks/colab_train.ipynb)
python -m liveness.train    --data-dir data --out-dir runs/resnet18 --model resnet18 --epochs 15
python -m liveness.evaluate --data-dir data --ckpt runs/resnet18/best.pt

# 3) Explain one prediction and launch the demo
python -m liveness.predict --ckpt runs/resnet18/best.pt --image face.jpg --cam cam.png
python app.py --ckpt runs/resnet18/best.pt
```

## Repository layout

```
src/liveness/
  data.py        dataset + transforms (mild augmentation, texture cues preserved)
  model.py       resnet18 / mobilenet_v3_small / efficientnet_b0, single-logit head
  train.py       AdamW + cosine schedule, AMP on GPU, class re-weighting, early stopping on val EER
  evaluate.py    test metrics, ROC (APCER vs BPCER), score histogram, confusion matrix
  metrics.py     APCER / BPCER / ACER / EER / AUC
  gradcam.py     Grad-CAM heatmaps
  face.py        face detection + crop
  inference.py, predict.py   single-image scoring (CLI)
scripts/         synthetic data generator, video frame extraction
notebooks/       Colab / Kaggle training notebook
tests/           metric checks + end-to-end smoke test
app.py           Gradio demo
```

## Method

- **Backbone:** ImageNet-pretrained ResNet-18 (He et al., CVPR 2016) by default, transfer learning with a 1-logit head.
- **Loss:** `BCEWithLogitsLoss` with `pos_weight` set from the class counts, because attacks usually outnumber real samples.
- **Augmentation:** light crop, flip and colour jitter only. Blur or heavy JPEG compression would erase moire, print and reflection cues.
- **Model selection:** best validation EER, with early stopping.
- **Explainability:** Grad-CAM (Selvaraju et al., ICCV 2017) on the last convolutional block, to check that the model looks at the face and not at a background shortcut (a frame, a phone edge).

## Results

To be filled after training on a real dataset. Report test metrics with the validation threshold, and add a cross-dataset row.

| Train set | Test set | Backbone | AUC | EER | APCER | BPCER | ACER |
|---|---|---|---|---|---|---|---|
| TBD | same dataset | ResNet-18 | TBD | TBD | TBD | TBD | TBD |
| TBD | **other** dataset | ResNet-18 | TBD | TBD | TBD | TBD | TBD |

Add the figures from `runs/<exp>/` (`roc_test.png`, `scores_test.png`, `confusion_test.png`) and one Grad-CAM example here.

## Limitations and ethics

- **Generalisation:** PAD models are known to degrade on unseen cameras, lighting and attack types. The cross-dataset row above is the honest test.
- **Bias:** performance can differ across skin tones, ages and lighting. Public datasets are not demographically balanced, so report per-group errors when metadata allows it, and discuss them.
- **Scope:** print and replay attacks only. 3D masks, deepfake injection into the camera feed and adversarial patches are not covered.
- **Single-frame model:** no temporal information (blinking, motion, rPPG). Aggregating scores over several frames is an easy improvement.
- **Not production software.** It is a research and learning project, not a certified security component.
- **Privacy:** face images are biometric data. Respect each dataset's licence, never commit data or checkpoints to the repository, and clear notebook outputs that display faces before publishing (keep only metrics and plots).

## Roadmap

- [ ] Train and report results on a public dataset, then cross-dataset evaluation
- [ ] Per-video score aggregation
- [ ] Auxiliary supervision (depth map or rPPG) to improve generalisation
- [ ] ONNX export and a lightweight mobile-friendly model

## References

- Z. Zhang, J. Yan, S. Liu, Z. Lei, D. Yi, S. Z. Li. *A face antispoofing database with diverse attacks.* ICB, 2012.
- I. Chingovska, A. Anjos, S. Marcel. *On the effectiveness of local binary patterns in face anti-spoofing.* BIOSIG, 2012.
- Z. Boulkenafet, J. Komulainen, L. Li, X. Feng, A. Hadid. *OULU-NPU: A mobile face presentation attack database with real-world variations.* IEEE FG, 2017.
- K. He, X. Zhang, S. Ren, J. Sun. *Deep residual learning for image recognition.* CVPR, 2016.
- R. R. Selvaraju et al. *Grad-CAM: Visual explanations from deep networks via gradient-based localization.* ICCV, 2017.
- ISO/IEC 30107-3:2017. *Biometric presentation attack detection, Part 3: Testing and reporting.*

## Author

Rachel Ereke BINAWAI. MIT licence, see `LICENSE`.

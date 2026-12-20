import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from prepare_kaggle_antispoofing import group_id, main, split_groups


def _video(path: Path, n=40):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 96))
    for i in range(n):
        w.write(np.full((96, 96, 3), (i * 5) % 255, np.uint8))
    w.release()


def test_split_is_by_person(tmp_path):
    root = tmp_path / "raw"
    for d in ("live_selfie", "live_video", "printouts", "replay"):
        (root / d).mkdir(parents=True)
    rows = []
    for p in range(8):  # 8 people
        pid = f"000{p}abcd12"
        sel = f"live_selfie/{pid}--sub1__Phone.jpg"
        vid = f"live_video/{pid}--sub1__Phone.avi"
        prn = f"printouts/{pid}--sub1__Phone.avi"
        rep = f"replay/{pid}--sub2__A__B.avi"
        Image.fromarray(np.full((96, 96, 3), 120, np.uint8)).save(root / sel)
        for rel in (vid, prn, rep):
            _video(root / rel)
        # the real CSV lists selfies with a wrong .mp4 extension
        rows.append({"live_selfie": sel.replace(".jpg", ".mp4"), "live_video": vid,
                     "cut-out_printouts": "", "printouts": prn, "replay": rep})
    with open(root / "anti-spoofing.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["live_selfie", "live_video", "cut-out_printouts", "printouts", "replay"])
        wr.writeheader()
        wr.writerows(rows)

    out = tmp_path / "data"
    main(["--root", str(root), "--output", str(out), "--keep-undetected", "--every", "10",
          "--max-per-video", "3", "--size", "64"])

    seen = {}
    for split in ("train", "val", "test"):
        for img in (out / split).rglob("*.jpg"):
            pid = img.name.split("__")[1]
            assert seen.setdefault(pid, split) == split  # a person lives in ONE split only
    assert len(seen) == 8
    assert any((out / "train" / "real").glob("*.jpg")) and any((out / "train" / "spoof").glob("*.jpg"))
    assert json.loads((out / "summary.json").read_text())["people_per_split"]["test"] >= 1


def test_helpers():
    assert group_id("live_selfie/0001e96803--62294efac__Xiaomi note.jpg") == "0001e96803"
    s = split_groups([f"g{i}" for i in range(20)], 0.15, 0.15, seed=0)
    assert set(s.values()) == {"train", "val", "test"}

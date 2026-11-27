#!/usr/bin/env python3
"""Train ultralytics on AES-256-GCM encrypted images, decrypting in memory only.

Encrypted files: *.enc under an images/ tree; plaintext labels/*.txt are mapped
automatically. Key: YOLO_ENC_KEY env (64 hex) or prompt. Decrypted pixels never
touch disk, and plots= / cache= are forced off to avoid plaintext side files.
"""
import argparse
import getpass
import os
import sys
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MAGIC = b"ENC1"


def get_key() -> bytes:
    k = os.environ.get("YOLO_ENC_KEY", "").strip()
    if not k:
        k = getpass.getpass("AES-256 key (64 hex chars): ").strip()
    key = bytes.fromhex(k)
    if len(key) != 32:
        sys.exit("key must be 32 bytes (64 hex chars)")
    return key


KEY = get_key()
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_aes = AESGCM(KEY)


def _decrypt(path) -> bytes:
    blob = Path(path).read_bytes()
    if blob[:4] != MAGIC:
        raise ValueError(f"not an ENC1 file: {path}")
    return _aes.decrypt(blob[4:16], blob[16:], None)


def _is_enc(path) -> bool:
    return str(path).lower().endswith(".enc")


import ultralytics.data.base as _base
import ultralytics.data.utils as _du
from ultralytics.data.utils import IMG_FORMATS

IMG_FORMATS.add("enc")

_orig_imread = _du.imread


def enc_imread(filename, flags=cv2.IMREAD_COLOR):
    if _is_enc(filename):
        return cv2.imdecode(np.frombuffer(_decrypt(filename), np.uint8), flags)
    return _orig_imread(filename, flags)


_base.imread = enc_imread
_du.imread = enc_imread

_orig_check_image = _du.check_image


def enc_check_image(im_file):
    if _is_enc(im_file):
        im = Image.open(BytesIO(_decrypt(im_file)))
        w, h = im.size
        assert h > 9 and w > 9, f"image size {(h, w)} <10 pixels"
        return "", (h, w)
    return _orig_check_image(im_file)


_du.check_image = enc_check_image


def main() -> None:
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/yolov8n.pt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--project", default="/data/runs")
    ap.add_argument("--name", default="enc_demo")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    YOLO(a.model).train(
        data=a.data,
        epochs=a.epochs,
        batch=a.batch,
        imgsz=a.imgsz,
        project=a.project,
        name=a.name,
        device=a.device,
        workers=a.workers,
        plots=False,
        cache=False,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()

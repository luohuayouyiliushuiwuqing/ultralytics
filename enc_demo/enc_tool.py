#!/usr/bin/env python3
"""AES-256-GCM image encryption tool.

Per-file format: b"ENC1" (4B) + 12B nonce + AES-GCM ciphertext(with tag).
Key: 32-byte hex from env YOLO_ENC_KEY, or interactive prompt. Key never hits disk.

Usage:
  enc_tool.py encrypt SRC_DIR DST_DIR [--ext jpg,jpeg,png]
  enc_tool.py decrypt SRC_DIR DST_DIR [--suffix .jpg]
"""
import argparse
import getpass
import os
import sys
from pathlib import Path

MAGIC = b"ENC1"


def get_key() -> bytes:
    k = os.environ.get("YOLO_ENC_KEY", "").strip()
    if not k:
        k = getpass.getpass("AES-256 key (64 hex chars): ").strip()
    key = bytes.fromhex(k)
    if len(key) != 32:
        sys.exit("key must be 32 bytes (64 hex chars)")
    return key


def main() -> None:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["encrypt", "decrypt"])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--ext", default="jpg,jpeg,png,bmp,webp")
    ap.add_argument("--suffix", default=".jpg")
    a = ap.parse_args()
    aes = AESGCM(get_key())
    exts = {"." + e.strip(".").lower() for e in a.ext.split(",") if e.strip()}
    src, dst = Path(a.src), Path(a.dst)
    n = 0
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        if a.mode == "encrypt":
            if p.suffix.lower() not in exts:
                continue
            nonce = os.urandom(12)
            out = dst / p.relative_to(src).with_suffix(".enc")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(MAGIC + nonce + aes.encrypt(nonce, p.read_bytes(), None))
        else:
            if p.suffix.lower() != ".enc":
                continue
            blob = p.read_bytes()
            if blob[:4] != MAGIC:
                sys.exit(f"bad magic: {p}")
            out = dst / p.relative_to(src).with_suffix(a.suffix)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(aes.decrypt(blob[4:16], blob[16:], None))
        n += 1
    print(f"{a.mode}: {n} files -> {dst}")


if __name__ == "__main__":
    main()

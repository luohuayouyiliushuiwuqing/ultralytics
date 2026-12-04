#!/usr/bin/env python3
"""ONNX -> RKNN 转换（Rockchip）。支持 int8 量化标定（由图片目录驱动）。

用法:
  # int8 量化
  python convert_rknn.py --onnx ../models/v8_zoo.onnx --out ../models/v8_int.rknn \
      --dataset /path/to/calib_images --num 120
  # float（不量化）
  python convert_rknn.py --onnx ../models/v8_zoo.onnx --out ../models/v8_fp.rknn --no-quant
"""
import argparse
import os

from rknn.api import RKNN

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def find_images(directory):
    imgs = []
    for root, _, files in os.walk(directory):
        for f in files:
            if f.lower().endswith(IMG_EXTS) and " " not in f:
                imgs.append(os.path.join(root, f))
    return sorted(imgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="rk3588")
    ap.add_argument("--dataset", default="", help="标定图片目录（int8 量化用）")
    ap.add_argument("--num", type=int, default=120, help="标定图片数量上限")
    ap.add_argument("--no-quant", action="store_true", help="只转 float，不量化")
    a = ap.parse_args()

    quant = (not a.no_quant) and a.dataset
    ds_txt = None
    if quant:
        imgs = find_images(a.dataset)
        if not imgs:
            raise SystemExit("标定目录无图片: " + a.dataset)
        imgs = imgs[: a.num]
        ds_txt = os.path.abspath("_calib_list.txt")
        with open(ds_txt, "w") as fp:
            fp.write("\n".join(imgs) + "\n")
        print("calib images: %d -> %s" % (len(imgs), ds_txt))

    rknn = RKNN(verbose=False)
    rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]],
                target_platform=a.target)
    if rknn.load_onnx(model=a.onnx) != 0:
        raise SystemExit("load_onnx 失败: " + a.onnx)
    if rknn.build(do_quantization=bool(quant), dataset=ds_txt) != 0:
        raise SystemExit("build 失败")
    if rknn.export_rknn(a.out) != 0:
        raise SystemExit("export_rknn 失败")
    rknn.release()
    print("done -> %s (quant=%s, target=%s)" % (a.out, bool(quant), a.target))


if __name__ == "__main__":
    main()

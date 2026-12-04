#!/usr/bin/env python3
"""Ultralytics YOLOv8(.pt) -> ONNX(zoo 布局)，供 Rockchip rknn 转换使用。

只支持 YOLOv8（reg_max>1 的 DFL 头）：每个尺度导出
  box_raw[1,4*reg_max,gh,gw] + score_sigmoid[1,nc,gh,gw]
共 3*nl = 6 路输出 (box/score)，不带 score_sum。
  说明: 9 路(带 score_sum) 在 rknn 上不可用——ReduceSum 会让量化器 KeyError，
  Conv 求通道和又会让板端 NPU job 超时(runtime 2.0.0b0/driver 0.9.8)。
其它模型（reg_max<=1）不支持。

用法:
  python export_onnx_zoo.py --model ../models/v8.pt --out ../models/v8_zoo.onnx
  python export_onnx_zoo.py --model ../models/v8.pt --out ../models/v8_zoo.onnx --imgsz 480 640
"""
import argparse
import torch
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="YOLOv8 .pt 路径")
    ap.add_argument("--out", required=True, help="输出 onnx 路径")
    ap.add_argument("--imgsz", nargs=2, type=int, default=[480, 640],
                    metavar=("H", "W"), help="输入高 宽，默认 480 640")
    ap.add_argument("--opset", type=int, default=12)
    a = ap.parse_args()

    H, W = a.imgsz
    y = YOLO(a.model)
    m = y.model.eval()
    h = m.model[-1]
    if int(getattr(h, "reg_max", 16)) <= 1:
        raise SystemExit("只支持 YOLOv8(reg_max>1)；当前模型 reg_max<=1")
    h.export = True
    h.rockchip_export = True

    names = ["b0", "s0", "b1", "s1", "b2", "s2"]
    dummy = torch.zeros(1, 3, H, W)
    torch.onnx.export(
        m, dummy, a.out,
        opset_version=a.opset,
        input_names=["images"],
        output_names=names,
        do_constant_folding=True,
    )
    print("exported", a.out, "| outputs=%s" % names)


if __name__ == "__main__":
    main()

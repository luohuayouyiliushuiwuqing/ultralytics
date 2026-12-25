import os
from pathlib import Path

from ultralytics import YOLO

run_path = Path.cwd().parent

model_path = "/data/ubuntu_train_1207/cls_fast_2026-12-08/runs/yolov8_ultra_cls64_relu/weights"  # "/data/runs/v8/Aviation-UAV-Drone/train_server/yolov8n/weights"
# 加载模型
model = YOLO(model=os.path.join(model_path, "best.pt"),task="classify")  # load a pretrained model (recommended for training)

model.export(format="rknnopt", imgsz=[64, 64], opset=9, device="0")  # rknn 480*640

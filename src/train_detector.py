"""Fine-tune YOLOv8n (COCO weights) to detect washers, then export detector.onnx.

    python -m src.train_detector --epochs 30            # (re-run with --resume to continue an interrupted run)
"""
import argparse, shutil
from pathlib import Path
from config import DETECT_DIR, MODELS_DIR, DET_IMGSZ

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--device", default="cpu", help="cpu | 0 (GPU)")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--export-only", action="store_true")
a = ap.parse_args()

from ultralytics import YOLO
runs = MODELS_DIR / "runs"; last = runs / "washer" / "weights" / "last.pt"; best = runs / "washer" / "weights" / "best.pt"
if not a.export_only:
    if a.resume and last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        m = YOLO(str(MODELS_DIR / "pretrained" / "yolov8n.pt"))
        m.train(data=str(DETECT_DIR / "washer.yaml"), imgsz=DET_IMGSZ, epochs=a.epochs, batch=a.batch, workers=0, device=a.device,
                project=str(runs), name="washer", exist_ok=True, plots=False, amp=False, cache="ram", patience=100,
                close_mosaic=3, flipud=0.5, fliplr=0.5, degrees=15, scale=0.5, hsv_h=0.02, hsv_s=0.5, hsv_v=0.45, mixup=0.0)
w = best if best.exists() else last
model = YOLO(str(w))
metrics = model.val(data=str(DETECT_DIR / "washer.yaml"), imgsz=DET_IMGSZ, device=a.device, plots=False, workers=0)
print(f"val  precision={metrics.box.mp:.3f} recall={metrics.box.mr:.3f} mAP50={metrics.box.map50:.3f} mAP50-95={metrics.box.map:.3f}")
shutil.copy(w, MODELS_DIR / "detector.pt")
onnx = model.export(format="onnx", imgsz=DET_IMGSZ, simplify=False, opset=17, dynamic=False)
shutil.copy(onnx, MODELS_DIR / "detector.onnx"); print("exported models/detector.onnx")

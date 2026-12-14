"""Train and export a four-class washer defect detector from the Roboflow YOLO data."""
import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

from config import MODELS_DIR, REPORTS_DIR
from src.prepare_defect_data import prepare_defect_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0", help="GPU index such as 0, or cpu")
    ap.add_argument("--patience", type=int, default=25)
    a = ap.parse_args()

    data_yaml = prepare_defect_data()
    spec = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = spec["names"]
    if int(spec.get("nc", len(names))) != len(names) or len(names) < 2:
        raise ValueError(f"Dataset class count is inconsistent in {data_yaml}; found {names}")

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    run_dir = MODELS_DIR / "runs" / "washer_defects"
    if run_dir.exists():
        shutil.rmtree(run_dir)

    # Fresh project training run from the public COCO initialization. The
    # model head is recreated for this dataset's classes.
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_yaml), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch,
        workers=0, device=a.device, project=str(MODELS_DIR / "runs"),
        name="washer_defects", exist_ok=True, plots=True, cache="ram",
        patience=a.patience, amp=True, seed=42, deterministic=True,
        optimizer="AdamW", lr0=0.001, lrf=0.01, weight_decay=0.0005,
        warmup_epochs=3, cos_lr=True, close_mosaic=12,
        hsv_h=0.015, hsv_s=0.35, hsv_v=0.30,
        degrees=25, translate=0.08, scale=0.35, shear=2.0,
        fliplr=0.5, flipud=0.5, mosaic=0.5, mixup=0.0, copy_paste=0.0,
    )

    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Training did not produce {best}")
    trained = YOLO(str(best))

    metric_lines = []
    for split in ("val", "test"):
        metrics = trained.val(data=str(data_yaml), split=split, imgsz=a.imgsz,
                              device=a.device, workers=0, plots=True)
        line = (f"{split}: precision={metrics.box.mp:.4f} recall={metrics.box.mr:.4f} "
                f"mAP50={metrics.box.map50:.4f} mAP50-95={metrics.box.map:.4f}")
        print(line, flush=True)
        metric_lines.append(line)

    shutil.copy2(best, MODELS_DIR / "detector.pt")
    onnx_path = trained.export(format="onnx", imgsz=a.imgsz, simplify=False,
                               opset=17, dynamic=False, nms=False)
    shutil.copy2(onnx_path, MODELS_DIR / "detector.onnx")
    (REPORTS_DIR / "detector_metrics.txt").write_text(
        "Classes: " + ", ".join(names) + "\n" + "\n".join(metric_lines) +
        "\nSee the dataset label counts and split composition before interpreting metrics. "
        "Split overlap or classes missing from validation/test can make the scores unreliable.\n",
        encoding="utf-8")
    print(f"Exported four-class detector to {MODELS_DIR / 'detector.onnx'}", flush=True)


if __name__ == "__main__":
    main()

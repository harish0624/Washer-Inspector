# Washer Inspector

Detect and classify the five classes in the current YOLO dataset:
**CutOut, Dent, Dull CutOut, Dull, and Non-Defective**. The detector predicts labeled washer regions; MobileNetV2,
ResNet50, and EfficientNetB0 classify each detected region.

## Run

Install runtime dependencies and start the GUI:

```powershell
pip install onnxruntime opencv-python numpy pillow
python gui_app.py
```

To inspect a photo from the command line:

```powershell
python predict_image.py photo.jpg --model ensemble
```

The phone camera can be selected with **Find cameras** after opening Iriun Webcam on both devices.

## Train the new dataset

The supplied `data/data.yaml` uses `data/train`, `data/valid`, and `data/test`. Training dependencies are in
`requirements.txt`. The training script creates a normalized YOLO copy from the three split folders, converts polygon
annotations to boxes, and deterministically keeps 55 Non-Defective training images. Validation and test sets stay unchanged;
the original data is not modified. Start a fresh detector run, train all three fresh classifier heads, and evaluate:

```powershell
python -m src.train_detector --epochs 120 --batch 16 --imgsz 640 --device 0
python -m src.train_classifiers --epochs 50 --batch 16 --device 0
python -m src.evaluate
```

The detector starts from generic YOLOv8n COCO weights. Each classifier starts from generic ImageNet weights and is fully
fine-tuned on crops derived from the new defect boxes. These are fresh Washer Inspector models; no previous Washer Inspector
checkpoint is resumed. `--device cpu` is available if CUDA is unavailable. Training saves ONNX models and fresh weights in
`models/`; validation reports and training curves are written to `reports/`.

## Dataset limitations

The current dataset has 526 images and 574 labeled boxes. CutOut has no examples in `valid` or `test`; the other four
classes appear in those splits. Source-name groups overlap across train, validation, and test, likely placing views or
lighting variants of the same washer in multiple splits. Scores can overstate performance on new washers. Use unseen
physical washers in validation and test, and include every class in each split before treating scores as generalization
evidence.

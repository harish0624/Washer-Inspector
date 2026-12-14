# Washer Inspector – detect, then classify

Pipeline: **YOLOv8n finds the washer → crop → MobileNetV2 / ResNet50 / EfficientNetB0 classify it (7 classes: non_defective, cutout, damagedent, dent, dull, dull_cutout, gas_cutbulge).**
Whole prediction has a **2-second budget**: if no washer is found → *"No results found"*; if the ensemble would not fit, only the models that fit
(best first) are used; *Auto* mode uses just the best model (picked by validation macro-F1 → `models/model_meta.json`).
Run-time needs only `onnxruntime`, `opencv`, `numpy`, `pillow`, `tkinter` – no PyTorch/TensorFlow.

## Run
```
pip install onnxruntime opencv-python numpy pillow
python gui_app.py                                   # upload image / live camera / capture
python predict_image.py photo.jpg --model ensemble  # command line (auto | ensemble | mobilenet | resnet50 | efficientnet)
```
GUI: *Upload image* → ensemble result. *Start live camera* → detection + best model on every frame (camera, GUI and inference run
in separate threads). *Capture & analyze* → freezes the frame and runs the full ensemble. Model dropdown changes the model.

## Retrain (pip install -r requirements.txt)
```
python download_weights.py                                  # YOLOv8n(COCO) + ImageNet weights from GitHub releases
python -m src.make_detect_data --raw path/to/Samples        # optional: rebuild the detection set (already included in data/detect)
python -m src.train_detector --epochs 30                    # add --device 0 for a GPU; --resume to continue
python -m src.make_crops                                    # detector -> 224x224 crops for the classifiers
python -m src.train_classifiers                             # 3 classifiers -> models/*.onnx
python -m src.evaluate                                      # reports/summary.md + models/model_meta.json
```
Classifier training fine-tunes the top blocks of each network on cached features of the frozen layers (CPU-friendly). Whole-network
fine-tuning with live augmentation is *not* implemented.

## Extra data
`tools/add_roboflow_data.py` merges a washer dataset from Roboflow Universe (needs your API key; **untested** – Roboflow was not reachable
where this was built). The shipped detector data = your photos + synthetic scenes (washer cut-outs pasted on cardboard, wood, paper, mats, noise
textures, 1-3 per image, random size/rotation/lighting, plus empty negatives).

## Results (be careful how you read them)
Detector (held-out photos, mostly synthetic scenes): precision 0.989, recall 1.000, mAP50 1.000, mAP50-95 0.867.

| split | model | images | accuracy | macro-F1 | defect recall | defect precision |
|---|---|---|---|---|---|---|
| val | MobileNetV2 | 171 | 0.661 | 0.537 | 0.702 | 0.988 |
| val | ResNet50 | 171 | 0.661 | 0.529 | 0.632 | 1.000 |
| val | EfficientNetB0 | 171 | 0.667 | 0.524 | 0.500 | 1.000 |
| val | Ensemble | 171 | 0.667 | 0.531 | 0.605 | 1.000 |
| test | MobileNetV2 | 150 | 0.873 | 0.938 | 0.989 | 0.836 |
| test | ResNet50 | 150 | 0.900 | 0.871 | 0.925 | 0.915 |
| test | EfficientNetB0 | 150 | 0.867 | 0.824 | 0.860 | 0.920 |
| test | Ensemble | 150 | 0.907 | 0.924 | 0.946 | 0.907 |

* Only 37 real photos exist (1–4 per defect type); everything else is augmentation. Splits are by photo.
* **Validation: `damagedent`, `dull` and `gas_cutbulge` are all predicted as `non_defective` (0 % recall)**; `cutout`, `dent`, `dull_cutout` are 100 %.
  Each validation photo is the *other side* of the washer from the training photo, so the models did not generalise there.
* Test has no `cutout`, `dull` or `gas_cutbulge` images, and only 3 good + 1–2 defective photos per class – treat it as a rough indication.
* Ensemble is not better than the best single model on validation, so *Auto* (MobileNetV2) is the default for live preview.
* Timing measured on 1 CPU core: full 3-model ensemble 0.09–0.23 s, best model 0.02–0.07 s, "no washer" 0.07–0.18 s (after a ~6 s start-up).
* Not tested on a real webcam. Photos from the same sources the detector trained on were used for timing; add webcam photos to
  `data/detect` and the classification set and retrain for dependable live results.

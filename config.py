"""Central configuration."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "all_augmented_dataset.csv"
DETECT_DIR = DATA_DIR / "detect"          # YOLO-format washer detection dataset
CROPS_DIR = DATA_DIR / "crops"            # 224x224 crops around detected washers (classifier input)
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

DET_IMGSZ = 640           # higher resolution for small defect regions
CLS_SIZE = 224            # classifier input size
CROP_MARGIN = 4.0         # defect crop context during four-class refinement
TIME_BUDGET_S = 2.0       # hard limit for one prediction
DET_CONF = 0.25

GOOD_CLASS = "non_defective"
MODEL_NAMES = ["mobilenet", "resnet50", "efficientnet"]
TIMM_NAMES = {"mobilenet": "mobilenetv2_100", "resnet50": "resnet50", "efficientnet": "efficientnet_b0"}
DISPLAY_NAMES = {"mobilenet": "MobileNetV2", "resnet50": "ResNet50", "efficientnet": "EfficientNetB0",
                 "ensemble": "Ensemble", "auto": "Auto (fastest best)",
                 "cutout": "CutOut", "cutout_defect": "CutOut",
                 "dent": "Dent", "dent_defect": "Dent",
                 "dull_cutout": "Dull CutOut", "dull_cutout_defect": "Dull CutOut",
                 "dull": "Dull", "dull_defect": "Dull"}
# ImageNet weights hosted on GitHub releases (download_weights.py fetches them)
WEIGHT_URLS = {
    "yolov8n.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
    "mobilenet": "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/mobilenetv2_100_ra-b33bc2c4.pth",
    "efficientnet": "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/efficientnet_b0_ra-3dd342df.pth",
    "resnet50": "https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth",
}

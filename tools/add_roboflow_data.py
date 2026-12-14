"""Merge an external washer detection dataset from Roboflow Universe into data/detect (single class 'washer').
UNTESTED in the build sandbox (Roboflow is blocked there) - check the result on a few images before training.

    pip install roboflow
    python tools/add_roboflow_data.py --key YOUR_KEY --workspace anton-lukml --project washers-and-bolts --version 1 --class-contains washer
Check the dataset's licence on its Roboflow page before using it."""
import argparse, shutil, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from roboflow import Roboflow
from config import DETECT_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--key", required=True); ap.add_argument("--workspace", required=True); ap.add_argument("--project", required=True)
ap.add_argument("--version", type=int, default=1); ap.add_argument("--class-contains", default="washer")
a = ap.parse_args()
tmp = Path("_roboflow_tmp"); ds = Rf = Roboflow(api_key=a.key).workspace(a.workspace).project(a.project).version(a.version).download("yolov8", location=str(tmp))
names = yaml.safe_load((tmp / "data.yaml").read_text())["names"]
names = list(names.values()) if isinstance(names, dict) else names
keep = {i for i, n in enumerate(names) if a.class_contains.lower() in n.lower()}
print("classes:", names, "-> keeping", [names[i] for i in keep])
n_img = 0
for split_src, split_dst in (("train", "train"), ("valid", "val"), ("test", "train")):
    for img in (tmp / split_src / "images").glob("*.*"):
        lab = tmp / split_src / "labels" / (img.stem + ".txt")
        lines = []
        if lab.exists():
            for l in lab.read_text().splitlines():
                p = l.split()
                if p and int(p[0]) in keep: lines.append("0 " + " ".join(p[1:5]))
        if not lines: continue                      # skip images without washers
        name = f"rf_{a.project}_{img.stem}"
        shutil.copy(img, DETECT_DIR / "images" / split_dst / f"{name}{img.suffix}")
        (DETECT_DIR / "labels" / split_dst / f"{name}.txt").write_text("\n".join(lines)); n_img += 1
shutil.rmtree(tmp, ignore_errors=True); print(f"added {n_img} images. Now re-run: python -m src.train_detector --epochs 30")

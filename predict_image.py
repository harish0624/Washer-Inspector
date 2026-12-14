"""python predict_image.py photo.jpg [more.jpg] [--model auto|ensemble|mobilenet|resnet50|efficientnet]"""
import argparse, os
import numpy as np
from PIL import Image, ImageOps
from src.engine import Inspector, pretty
from config import DISPLAY_NAMES
ap = argparse.ArgumentParser(); ap.add_argument("images", nargs="+"); ap.add_argument("--model", default="ensemble"); a = ap.parse_args()
Image.MAX_IMAGE_PIXELS = None; ins = Inspector()
for p in a.images:
    im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    if max(im.size) > 1600: s = 1600 / max(im.size); im = im.resize((int(im.width * s), int(im.height * s)))
    r = ins.predict(np.asarray(im), a.model)
    if r.status != "ok": print(f"{os.path.basename(p)}: {r.message}  ({r.elapsed:.2f}s)"); continue
    for i, d in enumerate(r.detections):
        print(f"{os.path.basename(p)} washer {i + 1}: {pretty(d.label)} {d.confidence:.1%}  P(defect)={d.p_defect:.1%}  "
              f"[{', '.join(DISPLAY_NAMES[n] for n in d.models_used)}]  {r.elapsed:.2f}s")

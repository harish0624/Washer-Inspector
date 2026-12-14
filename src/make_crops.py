"""Run the trained detector over the classification dataset and save 224x224 washer-centred crops."""
import cv2, numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
from config import CSV_PATH, DATA_DIR, CROPS_DIR, GOOD_CLASS, CLS_SIZE
from src.engine import Detector, crop_around

df = pd.read_csv(CSV_PATH)
df["class_name"] = np.where(df.label == "non_defective", GOOD_CLASS, df.defect_type)
det = Detector(); rows = []
for _, r in df.iterrows():
    img = np.asarray(Image.open(DATA_DIR / r.filepath).convert("RGB"))
    d = det.detect(img, 0.25)
    ok = len(d) > 0
    if ok:
        box = d[0]                                    # most confident detection
    else:                                             # fallback: dataset images were cropped with the washer near the centre
        h, w = img.shape[:2]; s = 0.2 * w; box = (w / 2 - s, h / 2 - s, w / 2 + s, h / 2 + s, 0.0)
    crop = crop_around(img, box)
    out = CROPS_DIR / r.split / f"{r.image_id}.jpg"; out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(crop).save(out, quality=95)
    rows.append(dict(image_id=r.image_id, crop_path=str(out.relative_to(DATA_DIR)), split=r.split, class_name=r.class_name,
                     condition=r.condition, source_image=r.source_image, det_ok=int(ok), det_conf=round(box[4], 3)))
out = pd.DataFrame(rows); out.to_csv(DATA_DIR / "crops.csv", index=False)
print("detector found a washer in %.1f%% of %d images" % (100 * out.det_ok.mean(), len(out)))
print((out.groupby("condition").det_ok.mean() * 100).round(1).to_string())

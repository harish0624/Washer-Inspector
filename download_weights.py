"""Download the pretrained weights (YOLOv8n COCO + ImageNet backbones) from GitHub releases."""
import urllib.request
from config import MODELS_DIR, WEIGHT_URLS
d = MODELS_DIR / "pretrained"; d.mkdir(parents=True, exist_ok=True)
for k, url in WEIGHT_URLS.items():
    out = d / (k if k.endswith(".pt") else f"{k}.pth")
    if out.exists() and out.stat().st_size > 1e6:
        print("have", out.name); continue
    print("downloading", out.name, "...")
    urllib.request.urlretrieve(url, out)
print("done")

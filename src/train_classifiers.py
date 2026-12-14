"""Train the three defect classifiers from this dataset's four-class YOLO boxes."""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import yaml
from PIL import Image, ImageEnhance, ImageOps
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from config import DATA_DIR, MODELS_DIR, REPORTS_DIR, TIMM_NAMES, CLS_SIZE
from src.prepare_defect_data import prepare_defect_data

SLUGS = []
MODEL_LRS = {"mobilenet": 2e-4, "resnet50": 1e-4, "efficientnet": 1.5e-4}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def records_for(split, data_root):
    rows = []
    base = data_root / split
    for label_file in sorted((base / "labels").glob("*.txt")):
        image = next((base / "images" / f"{label_file.stem}{ext}"
                      for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
                      if (base / "images" / f"{label_file.stem}{ext}").exists()), None)
        if image is None:
            raise FileNotFoundError(f"No image matches {label_file}")
        with Image.open(image) as im:
            width, height = im.size
        for line_no, line in enumerate(label_file.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            vals = line.split()
            cls = int(float(vals[0]))
            coords = list(map(float, vals[1:]))
            if len(coords) == 4:
                xc, yc, bw, bh = coords
            elif len(coords) >= 6 and len(coords) % 2 == 0:
                xs, ys = coords[::2], coords[1::2]
                xc, yc = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                bw, bh = max(xs) - min(xs), max(ys) - min(ys)
            else:
                raise ValueError(f"Invalid YOLO box/polygon at {label_file}:{line_no}: {line}")
            if not 0 <= cls < len(SLUGS):
                raise ValueError(f"Unexpected class id {cls} in {label_file}")
            rows.append({"image": image, "split": split, "class_id": cls,
                         "box": (xc * width, yc * height, bw * width, bh * height)})
    return rows


def class_slugs(data_yaml):
    spec = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = spec["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda v: int(v))]
    slugs = [re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_") for name in names]
    if len(slugs) < 2 or len(set(slugs)) != len(slugs):
        raise ValueError(f"Expected distinct dataset class names, found {names}")
    if int(spec.get("nc", len(slugs))) != len(slugs):
        raise ValueError(f"Dataset nc does not match class names: {spec}")
    return slugs


class DefectCrops(Dataset):
    def __init__(self, rows, training=False):
        self.rows = rows
        self.training = training
        self.transform = transforms.Compose([
            transforms.Resize((CLS_SIZE, CLS_SIZE)),
            transforms.RandomHorizontalFlip() if training else transforms.Lambda(lambda x: x),
            transforms.RandomVerticalFlip() if training else transforms.Lambda(lambda x: x),
            transforms.RandomApply([transforms.ColorJitter(brightness=0.18, contrast=0.18,
                                                            saturation=0.12, hue=0.025)], p=0.8) if training else transforms.Lambda(lambda x: x),
            transforms.RandomAffine(degrees=18, translate=(0.06, 0.06), scale=(0.9, 1.12)) if training else transforms.Lambda(lambda x: x),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        image = Image.open(r["image"]).convert("RGB")
        xc, yc, bw, bh = r["box"]
        # The labels mark the defect region. Include enough of the washer
        # around it to preserve context while keeping the defect prominent.
        side = max(24, int(round(max(bw, bh) * 4.0)))
        x0, y0 = round(xc - side / 2), round(yc - side / 2)
        x1, y1 = x0 + side, y0 + side
        pad = (max(0, -x0), max(0, -y0), max(0, x1 - image.width), max(0, y1 - image.height))
        if any(pad):
            image = ImageOps.expand(image, border=pad, fill=None)
            x0 += pad[0]; x1 += pad[0]; y0 += pad[1]; y1 += pad[1]
        crop = image.crop((x0, y0, x1, y1))
        if self.training and random.random() < 0.25:
            crop = ImageEnhance.Color(crop).enhance(random.uniform(0.75, 1.25))
        return self.transform(crop), r["class_id"]


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    losses, ys, ps = [], [], []
    loss_fn = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses.append(loss_fn(logits, y).item() * len(y))
        ys.extend(y.cpu().numpy().tolist())
        ps.extend(torch.softmax(logits, 1).cpu().numpy())
    probs = np.asarray(ps, dtype=np.float32)
    yp = probs.argmax(1)
    return sum(losses) / max(1, len(ys)), np.asarray(ys), probs, float(accuracy_score(ys, yp)), float(f1_score(ys, yp, labels=sorted(set(ys)), average="macro", zero_division=0))


class Export(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x / 255.0 - self.mean) / self.std
        return torch.softmax(self.model(x), dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["mobilenet", "resnet50", "efficientnet"])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--device", default="0", help="GPU index such as 0, or cpu")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    device = torch.device(f"cuda:{a.device}" if a.device != "cpu" and torch.cuda.is_available() else "cpu")
    global SLUGS
    training_yaml = prepare_defect_data()
    data_root = training_yaml.parent
    SLUGS = class_slugs(training_yaml)
    train_rows, val_rows, test_rows = (records_for(s, data_root) for s in ("train", "valid", "test"))
    classes = SLUGS
    MODELS_DIR.mkdir(exist_ok=True); REPORTS_DIR.mkdir(exist_ok=True)
    (MODELS_DIR / "class_names.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    print("Device:", device, "| classes:", classes, flush=True)
    print("Boxes:", {s: dict(Counter(r["class_id"] for r in rows)) for s, rows in
                       (("train", train_rows), ("valid", val_rows), ("test", test_rows))}, flush=True)
    print((data_root / "sampling.txt").read_text(encoding="utf-8").strip(), flush=True)
    train_ds, val_ds, test_ds = DefectCrops(train_rows, True), DefectCrops(val_rows), DefectCrops(test_rows)
    counts = Counter(r["class_id"] for r in train_rows)
    weights = [1.0 / counts[r["class_id"]] for r in train_rows]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_rows), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=a.batch, sampler=sampler, num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=a.batch, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_ds, batch_size=a.batch, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")

    for name in a.models:
        if name not in TIMM_NAMES:
            raise ValueError(f"Unknown model {name}")
        started = time.time()
        print(f"\nLoading fresh {name} classifier initialized from ImageNet weights ...", flush=True)
        model = timm.create_model(TIMM_NAMES[name], pretrained=True, num_classes=len(classes)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=MODEL_LRS[name], weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs, eta_min=MODEL_LRS[name] / 100)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        best_f1, best_loss, best_state, stale = -1.0, float("inf"), None, 0
        history = []
        for epoch in range(1, a.epochs + 1):
            model.train(); total, total_n = 0.0, 0
            for x, y in train_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    logits = model(x); loss = criterion(logits, y)
                scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                total += float(loss.item()) * len(y); total_n += len(y)
            scheduler.step()
            val_loss, vy, vp, val_acc, val_f1 = predict(model, val_loader, device)
            history.append({"epoch": epoch, "train_loss": total / max(1, total_n), "val_loss": val_loss,
                            "val_accuracy": val_acc, "val_macro_f1_present_classes": val_f1,
                            "learning_rate": scheduler.get_last_lr()[0]})
            print(f"[{name}] {epoch:02d}/{a.epochs} train_loss={total/max(1,total_n):.4f} "
                  f"val_loss={val_loss:.4f} val_acc={val_acc:.3f} val_macro_f1={val_f1:.3f}", flush=True)
            if val_f1 > best_f1 + 1e-5 or (abs(val_f1 - best_f1) <= 1e-5 and val_loss < best_loss):
                best_f1, best_loss, stale = val_f1, val_loss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
            if stale >= a.patience:
                print(f"[{name}] early stopping after {epoch} epochs", flush=True)
                break
        if best_state is None:
            raise RuntimeError(f"No checkpoint selected for {name}")
        model.load_state_dict(best_state); model.eval()
        torch.save(model.state_dict(), MODELS_DIR / f"{name}_state.pt")
        pd.DataFrame(history).to_csv(REPORTS_DIR / f"history_{name}.csv", index=False)

        for split, loader in (("val", val_loader), ("test", test_loader)):
            loss, y, p, acc, f1 = predict(model, loader, device)
            np.save(REPORTS_DIR / f"y_{split}.npy", y)
            np.save(REPORTS_DIR / f"probs_{name}_{split}.npy", p)
            print(f"[{name}] {split}: loss={loss:.4f} accuracy={acc:.3f} macro_f1={f1:.3f}", flush=True)

        wrapper = Export(model.cpu()).eval()
        dummy = torch.rand(1, 3, CLS_SIZE, CLS_SIZE) * 255
        torch.onnx.export(wrapper, dummy, str(MODELS_DIR / f"{name}.onnx"),
                          input_names=["image"], output_names=["probs"],
                          opset_version=17, dynamo=False)
        import onnxruntime as ort
        session = ort.InferenceSession(str(MODELS_DIR / f"{name}.onnx"), providers=["CPUExecutionProvider"])
        actual = session.run(None, {"image": dummy.numpy()})[0]
        expected = wrapper(dummy).detach().numpy()
        print(f"[{name}] ONNX max parity error={np.abs(actual - expected).max():.3e} "
              f"training_time={time.time()-started:.0f}s", flush=True)


if __name__ == "__main__":
    main()

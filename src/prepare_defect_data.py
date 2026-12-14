"""Create a clean YOLO detection copy, converting polygon annotations to boxes."""
from pathlib import Path
import random
import shutil
import re

import yaml

from config import DATA_DIR

KEEP_NONDEFECTIVE_TRAIN_IMAGES = 55
SAMPLE_SEED = 42


def _class_names(names):
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda v: int(v))]
    return list(names)


def _class_id(names, target):
    for idx, name in enumerate(names):
        slug = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
        if slug == target:
            return idx
    return None


def box_row(line, source):
    parts = line.split()
    if len(parts) < 5:
        raise ValueError(f"Invalid annotation in {source}: {line}")
    class_id = int(float(parts[0]))
    coords = list(map(float, parts[1:]))
    if len(coords) == 4:
        xc, yc, width, height = coords
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        xs, ys = coords[::2], coords[1::2]
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        xc, yc = (left + right) / 2, (top + bottom) / 2
        width, height = right - left, bottom - top
    else:
        raise ValueError(f"Expected box or polygon annotation in {source}: {line}")
    return f"{class_id} {xc:.8f} {yc:.8f} {width:.8f} {height:.8f}"


def prepare_defect_data():
    source_yaml = DATA_DIR / "data.yaml"
    spec = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
    names = _class_names(spec["names"])
    if len(names) < 2:
        raise ValueError(f"Expected at least two dataset classes, found {names}")
    output = DATA_DIR / "defect_yolo"
    if output.exists():
        if output.resolve().parent != DATA_DIR.resolve():
            raise RuntimeError(f"Refusing to clear generated dataset outside {DATA_DIR}")
        shutil.rmtree(output)
    good_id = _class_id(names, "non_defective")
    if good_id is None:
        raise ValueError("The dataset must contain a Non-Defective class")

    train_labels = sorted((DATA_DIR / "train" / "labels").glob("*.txt"))
    good_train_labels = [p for p in train_labels if any(
        line.strip() and int(float(line.split()[0])) == good_id
        for line in p.read_text(encoding="utf-8-sig").splitlines())]
    rng = random.Random(SAMPLE_SEED)
    keep_good = {p.name for p in rng.sample(good_train_labels,
                  min(KEEP_NONDEFECTIVE_TRAIN_IMAGES, len(good_train_labels)))}
    kept_good_stems = {Path(name).stem for name in keep_good}

    for split in ("train", "valid", "test"):
        image_source = DATA_DIR / split / "images"
        label_source = DATA_DIR / split / "labels"
        image_dest = output / split / "images"
        label_dest = output / split / "labels"
        image_dest.mkdir(parents=True)
        label_dest.mkdir(parents=True)
        for image in image_source.iterdir():
            if image.is_file():
                if split == "train" and image.stem in {p.stem for p in good_train_labels} and image.stem not in kept_good_stems:
                    continue
                shutil.copy2(image, image_dest / image.name)
        for label in label_source.glob("*.txt"):
            if split == "train" and label.name in {p.name for p in good_train_labels} and label.name not in keep_good:
                continue
            rows = [box_row(line, label) for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            (label_dest / label.name).write_text("\n".join(rows), encoding="utf-8")
    (output / "sampling.txt").write_text(
        f"Seed: {SAMPLE_SEED}\nNon-Defective training images kept: {len(keep_good)} of {len(good_train_labels)}\n",
        encoding="utf-8")
    yolo_yaml = output / "data.yaml"
    with yolo_yaml.open("w", encoding="utf-8") as stream:
        yaml.safe_dump({"path": str(output.resolve()), "train": "train/images", "val": "valid/images",
                        "test": "test/images", "nc": len(names), "names": names}, stream, sort_keys=False)
    return yolo_yaml

"""ONNX inference: four-class defect detector followed by three crop classifiers."""
from __future__ import annotations
import json, os, time
from dataclasses import dataclass, field

import cv2
import numpy as np
import onnxruntime as ort

from config import (MODELS_DIR, DET_IMGSZ, CLS_SIZE, CROP_MARGIN, TIME_BUDGET_S,
                    DET_CONF, MODEL_NAMES, DISPLAY_NAMES, GOOD_CLASS)


def _session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class Detector:
    def __init__(self, path=MODELS_DIR / "detector.onnx", imgsz=DET_IMGSZ, num_classes=4):
        self.s = _session(path)
        self.inp = self.s.get_inputs()[0].name
        self.imgsz = imgsz
        self.num_classes = num_classes

    def _run(self, img, conf, iou=0.5):
        h, w = img.shape[:2]
        r = self.imgsz / max(h, w)
        nh, nw = max(1, round(h * r)), max(1, round(w * r))
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        dh, dw = (self.imgsz - nh) // 2, (self.imgsz - nw) // 2
        canvas[dh:dh + nh, dw:dw + nw] = cv2.resize(
            img, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        x = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        raw = np.asarray(self.s.run(None, {self.inp: x})[0])
        if raw.ndim == 3:
            raw = raw[0]
        if raw.shape[0] < raw.shape[1]:
            raw = raw.T
        if raw.shape[1] == self.num_classes + 4:  # YOLO rows: xywh + class scores
            xywh, scores = raw[:, :4], raw[:, 4:]
        elif raw.shape[1] == 6:  # end-to-end rows: xywh, score, class ID
            xywh = raw[:, :4]
            cls_ids = np.clip(raw[:, 5].astype(int), 0, self.num_classes - 1)
            scores = np.zeros((len(raw), self.num_classes), dtype=np.float32)
            scores[np.arange(len(raw)), cls_ids] = raw[:, 4]
        else:
            raise RuntimeError(f"Expected {self.num_classes}-class detector output, got {raw.shape}")
        cls_ids = scores.argmax(axis=1)
        confs = scores[np.arange(len(scores)), cls_ids]
        valid = confs >= conf
        if not np.any(valid):
            return []
        xywh, confs, cls_ids = xywh[valid], confs[valid], cls_ids[valid]
        boxes = np.stack([
            (xywh[:, 0] - xywh[:, 2] / 2 - dw) / r,
            (xywh[:, 1] - xywh[:, 3] / 2 - dh) / r,
            xywh[:, 2] / r, xywh[:, 3] / r,
        ], 1)
        out = []
        for cid in np.unique(cls_ids):
            indices = np.flatnonzero(cls_ids == cid)
            keep = cv2.dnn.NMSBoxes(boxes[indices].tolist(), confs[indices].tolist(), conf, iou)
            for local in np.asarray(keep).flatten():
                i = indices[int(local)]
                x0, y0, bw, bh = boxes[i]
                out.append((float(max(x0, 0)), float(max(y0, 0)),
                            float(min(x0 + bw, w)), float(min(y0 + bh, h)),
                            float(confs[i]), int(cid)))
        return sorted(out, key=lambda d: -d[4])

    def detect(self, img, conf=DET_CONF, deadline=None):
        detections = self._run(img, conf)
        if detections:
            return detections
        tries = [lambda: self._run(img, max(0.08, conf * 0.55)),
                 lambda: self._run(self._clahe(img), max(0.10, conf * 0.65)),
                 lambda: self._zoom(img, 0.6, max(0.10, conf * 0.65))]
        for retry in tries:
            if deadline is not None and time.perf_counter() > deadline:
                break
            detections = retry()
            if detections:
                return detections
        return []

    @staticmethod
    def _clahe(img):
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l = cv2.createCLAHE(3.0, (8, 8)).apply(lab[..., 0])
        return cv2.cvtColor(np.dstack([l, lab[..., 1], lab[..., 2]]), cv2.COLOR_LAB2RGB)

    def _zoom(self, img, frac, conf):
        h, w = img.shape[:2]
        ch, cw = int(h * frac), int(w * frac)
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        return [(x0 + a, y0 + b, x0 + c, y0 + d, score, cls)
                for a, b, c, d, score, cls in self._run(img[y0:y0 + ch, x0:x0 + cw], conf)]


def crop_around(img, box, margin=CROP_MARGIN, size=CLS_SIZE):
    """Square context crop centered on a defect box, with reflected edge padding."""
    x0, y0, x1, y1 = box[:4]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(16, int(round(margin * max(x1 - x0, y1 - y0))))
    pad = side
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    sx, sy = int(round(cx - side / 2)) + pad, int(round(cy - side / 2)) + pad
    crop = padded[sy:sy + side, sx:sx + side]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_CUBIC)


class Classifier:
    def __init__(self, name):
        self.name = name
        self.s = _session(MODELS_DIR / f"{name}.onnx")
        self.inp = self.s.get_inputs()[0].name
        self.t_est = 0.15

    def probs(self, crop_rgb224):
        x = crop_rgb224.transpose(2, 0, 1)[None].astype(np.float32)
        t = time.perf_counter()
        p = self.s.run(None, {self.inp: x})[0][0]
        self.t_est = 0.6 * self.t_est + 0.4 * (time.perf_counter() - t)
        return p


@dataclass
class Detection:
    box: tuple
    det_conf: float
    label: str
    confidence: float
    is_defective: bool
    p_defect: float
    probs: dict
    per_model: dict
    models_used: list
    crop: np.ndarray | None = None


@dataclass
class Result:
    status: str
    message: str
    elapsed: float
    detections: list = field(default_factory=list)
    mode_used: str = ""

    @property
    def main(self):
        return self.detections[0] if self.detections else None


def pretty(label):
    if label == GOOD_CLASS:
        return "Good (no defect)"
    return DISPLAY_NAMES.get(label, label.replace("_", " ").title()) + " defect"


class Inspector:
    def __init__(self, models_dir=MODELS_DIR):
        self.classes = json.loads((models_dir / "class_names.json").read_text())
        meta = json.loads((models_dir / "model_meta.json").read_text()) if (models_dir / "model_meta.json").exists() else {}
        self.det = Detector(models_dir / "detector.onnx", num_classes=len(self.classes))
        available = [n for n in MODEL_NAMES if (models_dir / f"{n}.onnx").exists()]
        order = [n for n in meta.get("order", MODEL_NAMES) if n in available]
        order += [n for n in available if n not in order]
        self.models = {n: Classifier(n) for n in order}
        self.best = order[0] if order else None
        self.meta = meta
        if not self.models:
            raise FileNotFoundError("No defect classifier ONNX files found in models/")
        self.warmup()

    @property
    def available(self):
        return list(self.models)

    def warmup(self):
        z = np.zeros((CLS_SIZE, CLS_SIZE, 3), np.uint8)
        for model in self.models.values():
            model.probs(z)
        self.det._run(np.zeros((240, 320, 3), np.uint8), 0.5)

    def classify(self, crop, mode, deadline):
        if mode in ("auto", "best"):
            names = [self.best]
        elif mode == "ensemble":
            names = list(self.models)
        else:
            names = [mode]
        per, used = {}, []
        for i, name in enumerate(names):
            if i > 0 and time.perf_counter() + self.models[name].t_est * 1.3 > deadline:
                break
            per[name] = self.models[name].probs(crop)
            used.append(name)
        return np.mean([per[n] for n in used], axis=0), per, used

    def predict(self, img_rgb, mode="ensemble", budget=TIME_BUDGET_S,
                max_washers=4, det_conf=DET_CONF, want_crop=True):
        start = time.perf_counter()
        deadline = start + budget
        dets = self.det.detect(img_rgb, det_conf, deadline=deadline - 0.3)
        if not dets:
            return Result("no_washer", "No washer was detected", time.perf_counter() - start)
        out, mode_used = [], mode
        for k, d in enumerate(dets[:max_washers]):
            if time.perf_counter() > deadline and k > 0:
                break
            crop = crop_around(img_rgb, d)
            p, per, used = self.classify(crop, mode if k == 0 else "auto", deadline)
            if k == 0:
                mode_used = "ensemble" if len(used) > 1 else used[0]
            prior = np.zeros(len(self.classes), dtype=np.float32)
            if 0 <= d[5] < len(prior):
                prior[d[5]] = 1.0
            p = 0.7 * p + 0.3 * prior
            index = int(np.argmax(p))
            label = self.classes[index]
            good_index = self.classes.index(GOOD_CLASS) if GOOD_CLASS in self.classes else None
            out.append(Detection(
                box=tuple(d[:4]), det_conf=d[4], label=label, confidence=float(p[index]),
                is_defective=(label != GOOD_CLASS),
                p_defect=float(1.0 - p[good_index]) if good_index is not None else 1.0,
                probs={c: float(v) for c, v in zip(self.classes, p)},
                per_model={name: {c: float(v) for c, v in zip(self.classes, q)} for name, q in per.items()},
                models_used=used, crop=crop if want_crop else None))
        return Result("ok", "Defect detected", time.perf_counter() - start, out, mode_used)

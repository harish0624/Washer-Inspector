"""Fast ONNX inference: YOLO washer detector -> crop -> classifiers (single / best / ensemble) under a time budget.

Only needs onnxruntime + opencv + numpy at run time (no TensorFlow / PyTorch)."""
from __future__ import annotations
import json, os, time
from dataclasses import dataclass, field
import cv2, numpy as np
import onnxruntime as ort
from config import (MODELS_DIR, DET_IMGSZ, CLS_SIZE, CROP_MARGIN, TIME_BUDGET_S, DET_CONF, GOOD_CLASS,
                    MODEL_NAMES, DISPLAY_NAMES)


def _session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, min(4, os.cpu_count() or 1))
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class Detector:
    def __init__(self, path=MODELS_DIR / "detector.onnx", imgsz=DET_IMGSZ):
        self.s = _session(path); self.inp = self.s.get_inputs()[0].name; self.imgsz = imgsz

    def _run(self, img, conf, iou=0.5):
        h, w = img.shape[:2]; r = self.imgsz / max(h, w)
        nh, nw = max(1, round(h * r)), max(1, round(w * r))
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        dh, dw = (self.imgsz - nh) // 2, (self.imgsz - nw) // 2
        canvas[dh:dh + nh, dw:dw + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        x = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        p = self.s.run(None, {self.inp: x})[0][0].T            # (N, 5): cx cy w h score
        p = p[p[:, 4] >= conf]
        if not len(p): return []
        b = np.stack([(p[:, 0] - p[:, 2] / 2 - dw) / r, (p[:, 1] - p[:, 3] / 2 - dh) / r, p[:, 2] / r, p[:, 3] / r], 1)
        keep = cv2.dnn.NMSBoxes(b.tolist(), p[:, 4].tolist(), conf, iou)
        out = []
        for i in np.array(keep).flatten():
            x0, y0, bw, bh = b[i]
            out.append((float(max(x0, 0)), float(max(y0, 0)), float(min(x0 + bw, w)), float(min(y0 + bh, h)), float(p[i, 4])))
        return sorted(out, key=lambda d: -d[4])

    def detect(self, img, conf=DET_CONF, deadline=None):
        """Detect washers; if nothing is found, retry (lower confidence, contrast boost, zoomed centre) while time remains."""
        d = self._run(img, conf)
        if d: return d
        tries = [lambda: self._run(img, 0.12),
                 lambda: self._run(self._clahe(img), 0.15),
                 lambda: self._zoom(img, 0.6, 0.15)]
        for t in tries:
            if deadline is not None and time.perf_counter() > deadline: break
            d = t()
            if d: return d
        return []

    @staticmethod
    def _clahe(img):
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB); l = cv2.createCLAHE(3.0, (8, 8)).apply(lab[..., 0])
        return cv2.cvtColor(np.dstack([l, lab[..., 1], lab[..., 2]]), cv2.COLOR_LAB2RGB)

    def _zoom(self, img, frac, conf):
        h, w = img.shape[:2]; ch, cw = int(h * frac), int(w * frac); y0, x0 = (h - ch) // 2, (w - cw) // 2
        return [(x0 + a, y0 + b, x0 + c, y0 + d, s) for a, b, c, d, s in self._run(img[y0:y0 + ch, x0:x0 + cw], conf)]


def crop_around(img, box, margin=CROP_MARGIN, size=CLS_SIZE):
    """Square crop (margin x box size) around the detection, reflect-padded at the borders, resized to size x size."""
    x0, y0, x1, y1 = box[:4]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(16, int(round(margin * max(x1 - x0, y1 - y0))))
    pad = side
    p = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    sx, sy = int(round(cx - side / 2)) + pad, int(round(cy - side / 2)) + pad
    c = p[sy:sy + side, sx:sx + side]
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_CUBIC)


class Classifier:
    def __init__(self, name):
        self.name = name; self.s = _session(MODELS_DIR / f"{name}.onnx"); self.inp = self.s.get_inputs()[0].name
        self.t_est = 0.15                                          # running estimate of seconds / image

    def probs(self, crop_rgb224):
        x = crop_rgb224.transpose(2, 0, 1)[None].astype(np.float32)   # 0..255, normalisation is inside the ONNX graph
        t = time.perf_counter(); p = self.s.run(None, {self.inp: x})[0][0]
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
    status: str                      # "ok" | "no_washer" | "timeout"
    message: str
    elapsed: float
    detections: list = field(default_factory=list)
    mode_used: str = ""

    @property
    def main(self):
        return self.detections[0] if self.detections else None


def pretty(label):
    return "Good (no defect)" if label == GOOD_CLASS else label.replace("_", " ").title() + " defect"


class Inspector:
    def __init__(self, models_dir=MODELS_DIR):
        self.classes = json.loads((models_dir / "class_names.json").read_text())
        meta = json.loads((models_dir / "model_meta.json").read_text()) if (models_dir / "model_meta.json").exists() else {}
        self.det = Detector(models_dir / "detector.onnx")
        have = [n for n in MODEL_NAMES if (models_dir / f"{n}.onnx").exists()]
        order = [n for n in meta.get("order", MODEL_NAMES) if n in have] + [n for n in have if n not in meta.get("order", [])]
        self.models = {n: Classifier(n) for n in order}              # insertion order = best first
        self.best = order[0] if order else None
        self.meta = meta
        if not self.models: raise FileNotFoundError("no classifier .onnx files in models/")
        self.warmup()

    @property
    def available(self): return list(self.models)

    def warmup(self):
        z = np.zeros((CLS_SIZE, CLS_SIZE, 3), np.uint8)
        for m in self.models.values(): m.probs(z)
        self.det._run(np.zeros((240, 320, 3), np.uint8), 0.5)

    def classify(self, crop, mode, deadline):
        """mode: 'ensemble' (as many models as fit in the budget, best first) | 'auto'/'best' | a model name."""
        if mode in ("auto", "best"): names = [self.best]
        elif mode == "ensemble": names = list(self.models)
        else: names = [mode]
        per, used = {}, []
        for i, n in enumerate(names):
            if i > 0 and time.perf_counter() + self.models[n].t_est * 1.3 > deadline: break   # next model would blow the budget
            per[n] = self.models[n].probs(crop); used.append(n)
        p = np.mean([per[n] for n in used], axis=0)
        return p, per, used

    def predict(self, img_rgb, mode="ensemble", budget=TIME_BUDGET_S, max_washers=4, det_conf=DET_CONF, want_crop=True):
        t0 = time.perf_counter(); deadline = t0 + budget
        dets = self.det.detect(img_rgb, det_conf, deadline=deadline - 0.3)
        if not dets:
            return Result("no_washer", "No results found - no washer detected in the image", time.perf_counter() - t0)
        out, gi = [], self.classes.index(GOOD_CLASS)
        mode_used = mode
        for k, d in enumerate(dets[:max_washers]):
            if time.perf_counter() > deadline and k > 0: break
            crop = crop_around(img_rgb, d)
            # later washers get only the best model so the whole thing stays inside the budget
            p, per, used = self.classify(crop, mode if k == 0 else "auto", deadline)
            if k == 0: mode_used = "ensemble" if len(used) > 1 else used[0]
            j = int(np.argmax(p)); lab = self.classes[j]
            out.append(Detection(box=tuple(d[:4]), det_conf=d[4], label=lab, confidence=float(p[j]), is_defective=lab != GOOD_CLASS,
                                 p_defect=float(1 - p[gi]), probs={c: float(v) for c, v in zip(self.classes, p)},
                                 per_model={n: {c: float(v) for c, v in zip(self.classes, q)} for n, q in per.items()},
                                 models_used=used, crop=crop if want_crop else None))
        el = time.perf_counter() - t0
        if el > budget * 1.5 and not out:
            return Result("timeout", "No results found - took too long", el)
        return Result("ok", "ok", el, out, mode_used)

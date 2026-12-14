"""Evaluate the trained classifiers + soft-voting ensemble from the saved probabilities; pick the best model."""
import json, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, recall_score, precision_score
from config import MODELS_DIR, REPORTS_DIR, MODEL_NAMES, DISPLAY_NAMES, GOOD_CLASS

classes = json.loads((MODELS_DIR / "class_names.json").read_text()); good = classes.index(GOOD_CLASS)
names = [n for n in MODEL_NAMES if (REPORTS_DIR / f"probs_{n}_val.npy").exists()]
rows, text = [], []
for split in ("val", "test"):
    y = np.load(REPORTS_DIR / f"y_{split}.npy"); P = {n: np.load(REPORTS_DIR / f"probs_{n}_{split}.npy") for n in names}
    P["ensemble"] = np.mean([P[n] for n in names], 0)
    for n, p in P.items():
        yp = p.argmax(1); t = (y != good).astype(int); q = (yp != good).astype(int)
        rows.append(dict(split=split, model=DISPLAY_NAMES[n], images=len(y), accuracy=round(accuracy_score(y, yp), 3),
                         macro_f1=round(f1_score(y, yp, labels=sorted(set(y)), average="macro", zero_division=0), 3),
                         defect_recall=round(recall_score(t, q, zero_division=0), 3), defect_precision=round(precision_score(t, q, zero_division=0), 3)))
        text.append(f"==== {DISPLAY_NAMES[n]} | {split} ====\n" + classification_report(y, yp, labels=list(range(len(classes))), target_names=classes, zero_division=0))
s = pd.DataFrame(rows); s.to_csv(REPORTS_DIR / "summary.csv", index=False)
(REPORTS_DIR / "classification_reports.txt").write_text("\n".join(text)); (REPORTS_DIR / "summary.md").write_text(s.to_markdown(index=False))
print(s.to_string(index=False))
v = s[(s.split == "val") & (s.model != "Ensemble")].copy(); inv = {DISPLAY_NAMES[n]: n for n in names}
v["key"] = v.model.map(inv); v = v.sort_values(["macro_f1", "accuracy"], ascending=False)
meta = {"best": v.key.iloc[0], "order": list(v.key), "val_macro_f1": dict(zip(v.key, v.macro_f1))}
(MODELS_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2)); print("model_meta:", meta)
print([t for t in text if "Ensemble | val" in t][0])

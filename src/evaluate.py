"""Evaluate the four defect classifiers and select model order from validation data."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix

from config import MODELS_DIR, REPORTS_DIR, MODEL_NAMES, DISPLAY_NAMES


def main():
    classes = json.loads((MODELS_DIR / "class_names.json").read_text(encoding="utf-8"))
    rows, reports = [], []
    trained = [name for name in MODEL_NAMES if (REPORTS_DIR / f"probs_{name}_val.npy").exists()]
    if not trained:
        raise FileNotFoundError("No validation probabilities; run src.train_classifiers first")

    for split in ("val", "test"):
        y = np.load(REPORTS_DIR / f"y_{split}.npy")
        probs = {name: np.load(REPORTS_DIR / f"probs_{name}_{split}.npy") for name in trained}
        probs["ensemble"] = np.mean([probs[n] for n in trained], axis=0)
        present = sorted(set(y.tolist()))
        for name, p in probs.items():
            pred = p.argmax(axis=1)
            acc = accuracy_score(y, pred)
            f1 = f1_score(y, pred, labels=present, average="macro", zero_division=0)
            rows.append({"split": split, "model": DISPLAY_NAMES.get(name, name.title()), "images": len(y),
                         "accuracy": round(float(acc), 4), "macro_f1_present_classes": round(float(f1), 4),
                         "classes_present": ", ".join(classes[i] for i in present)})
            reports.append(f"==== {DISPLAY_NAMES.get(name, name.title())} | {split} ====\n" +
                           classification_report(y, pred, labels=list(range(len(classes))),
                                                 target_names=classes, zero_division=0) +
                           "Confusion matrix (true rows, predicted columns):\n" +
                           str(confusion_matrix(y, pred, labels=list(range(len(classes))))) + "\n")

    result = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(exist_ok=True)
    result.to_csv(REPORTS_DIR / "summary.csv", index=False)
    columns = list(result.columns)
    markdown = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    markdown.extend("| " + " | ".join(str(row[c]) for c in columns) + " |" for _, row in result.iterrows())
    (REPORTS_DIR / "summary.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    (REPORTS_DIR / "classification_reports.txt").write_text("\n".join(reports), encoding="utf-8")
    with (REPORTS_DIR / "summary.md").open("a", encoding="utf-8") as stream:
        stream.write("\nMetrics cover only classes present in each split. CutOut has no validation or test boxes, "
                     "and source-name groups overlap across splits, so scores may overstate performance on new washers.\n")
    print(result.to_string(index=False))
    val = result[(result.split == "val") & (result.model != "Ensemble")].sort_values(
        ["macro_f1_present_classes", "accuracy"], ascending=False)
    inverse = {DISPLAY_NAMES[n]: n for n in trained}
    order = [inverse[name] for name in val.model]
    meta = {"best": order[0], "order": order,
            "val_macro_f1_present_classes": {inverse[row.model]: float(row.macro_f1_present_classes)
                                               for row in val.itertuples()},
            "classes": classes, "validation_classes_present": sorted(set(np.load(REPORTS_DIR / "y_val.npy").tolist()))}
    (MODELS_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("model_meta:", meta)


if __name__ == "__main__":
    main()

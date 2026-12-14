"""Train MobileNetV2 / ResNet50 / EfficientNetB0 (timm, ImageNet weights) on the detector-made crops, export ONNX.

CPU-friendly (cached) mode:: the frozen early layers are run ONCE per image (+ flips) and only the top
blocks (+ new head) are fine-tuned. 

    python -m src.train_classifiers --models mobilenet efficientnet resnet50
"""
from __future__ import annotations
import argparse, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from config import DATA_DIR, MODELS_DIR, REPORTS_DIR, TIMM_NAMES, CLS_SIZE, GOOD_CLASS

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255
CACHE = DATA_DIR / "cache"


def build(name, num_classes):
    m = timm.create_model(TIMM_NAMES[name], pretrained=False, num_classes=1000)
    sd = torch.load(MODELS_DIR / "pretrained" / f"{name}.pth", map_location="cpu")
    if "state_dict" in sd: sd = sd["state_dict"]
    print(name, "load:", m.load_state_dict(sd, strict=False))
    m.reset_classifier(num_classes)
    return m


def split(m, name):
    """(frozen trunk, trainable top) such that top(trunk(x)) == m(x)."""
    if name == "resnet50":
        trunk = nn.Sequential(m.conv1, m.bn1, m.act1, m.maxpool, m.layer1, m.layer2, m.layer3)
        top = nn.Sequential(m.layer4, m.global_pool, m.fc)
    else:  # mobilenetv2_100 / efficientnet_b0 (timm EfficientNet class)
        trunk = nn.Sequential(m.conv_stem, m.bn1, *m.blocks[:5])
        top = nn.Sequential(*m.blocks[5:], m.conv_head, m.bn2, m.global_pool, nn.Dropout(0.2), m.classifier)
    return trunk, top


def load_split(df, flips):
    X, Y = [], []
    for _, r in df.iterrows():
        a = np.asarray(Image.open(DATA_DIR / r.crop_path).convert("RGB").resize((CLS_SIZE, CLS_SIZE)))
        for f in flips:
            b = a[:, ::-1] if f in ("h", "hv") else a
            b = b[::-1] if f in ("v", "hv") else b
            X.append(np.ascontiguousarray(b)); Y.append(r.y)
    return torch.from_numpy(np.stack(X)).permute(0, 3, 1, 2).float(), torch.tensor(Y)


@torch.no_grad()
def features(trunk, X, bs=32):
    trunk.eval(); out = []
    for i in range(0, len(X), bs):
        out.append(trunk((X[i:i + bs] - MEAN) / STD).half())
    return torch.cat(out)


def macro_f1(y, p, ncls):
    present = sorted(set(y.tolist()))
    return f1_score(y, p, labels=present, average="macro", zero_division=0)


class Export(nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return F.softmax(self.m((x - MEAN) / STD), dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["mobilenet", "efficientnet", "resnet50"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max-seconds", type=float, default=1e9, help="stop training gracefully after this many seconds")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    df = pd.read_csv(DATA_DIR / "crops.csv")
    classes = sorted(df.class_name.unique()); idx = {c: i for i, c in enumerate(classes)}
    df["y"] = df.class_name.map(idx)
    (MODELS_DIR / "class_names.json").write_text(json.dumps(classes, indent=2)); REPORTS_DIR.mkdir(exist_ok=True)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    cw = torch.tensor(compute_class_weight("balanced", classes=np.arange(len(classes)), y=tr.y.values), dtype=torch.float32)
    print("classes:", classes, "| train/val/test:", len(tr), len(va), len(te))

    for name in a.models:
        t_all = time.time()
        m = build(name, len(classes)); trunk, top = split(m, name)
        m.eval(); trunk.eval(); top.eval()
        with torch.no_grad():
            x = torch.rand(2, 3, CLS_SIZE, CLS_SIZE) * 255
            assert torch.allclose(top(trunk((x - MEAN) / STD)), m((x - MEAN) / STD), atol=1e-4), "split mismatch"
        flips = ["n", "h"] if name == "resnet50" else ["n", "h", "v", "hv"]
        cf = {s: CACHE / f"{name}_{s}.pt" for s in ("train", "val", "test")}
        if not all(p.exists() for p in cf.values()):
            t = time.time()
            for s, d, fl in (("train", tr, flips), ("val", va, ["n"]), ("test", te, ["n"])):
                X, Y = load_split(d, fl); torch.save((features(trunk, X), Y), cf[s]); print(f"  cached {s} features {tuple(X.shape)} ({time.time() - t:.0f}s)")
        (Ftr, Ytr), (Fva, Yva), (Fte, Yte) = (torch.load(cf[s]) for s in ("train", "val", "test"))

        params = [{"params": [p for mod in top[:-1] for p in mod.parameters()], "lr": a.lr},
                  {"params": top[-1].parameters(), "lr": a.lr * 4}]
        opt = torch.optim.AdamW(params, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 4], epochs=a.epochs, steps_per_epoch=int(np.ceil(len(Ftr) / a.batch)))
        best, best_state, hist = (-1, 1e9), None, []
        for ep in range(a.epochs):
            top.train()
            for mod in top.modules():
                if isinstance(mod, nn.modules.batchnorm._BatchNorm): mod.eval()      # keep ImageNet BN statistics
            perm = torch.randperm(len(Ftr)); tl = 0
            for i in range(0, len(perm), a.batch):
                b = perm[i:i + a.batch]
                loss = F.cross_entropy(top(Ftr[b].float()), Ytr[b], weight=cw, label_smoothing=0.05)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(b)
            top.eval()
            with torch.no_grad():
                lo = top(Fva.float()); vl = F.cross_entropy(lo, Yva).item(); vp = lo.argmax(1)
            f1 = macro_f1(Yva.numpy(), vp.numpy(), len(classes)); acc = (vp == Yva).float().mean().item()
            hist.append(dict(epoch=ep + 1, train_loss=tl / len(Ftr), val_loss=vl, val_acc=acc, val_macro_f1=f1))
            print(f"  [{name}] ep {ep + 1:2d}/{a.epochs} train_loss {tl / len(Ftr):.3f} val_loss {vl:.3f} val_acc {acc:.3f} val_f1 {f1:.3f}", flush=True)
            if (f1, -vl) > (best[0], -best[1]): best, best_state = (f1, vl), {k: v.clone() for k, v in top.state_dict().items()}
            if time.time() - t_all > a.max_seconds: print("  time limit reached, stopping early"); break
        top.load_state_dict(best_state); top.eval()
        pd.DataFrame(hist).to_csv(REPORTS_DIR / f"history_{name}.csv", index=False)
        with torch.no_grad():
            for s, Fx, Y in (("val", Fva, Yva), ("test", Fte, Yte)):
                np.save(REPORTS_DIR / f"probs_{name}_{s}.npy", F.softmax(top(Fx.float()), 1).numpy())
        np.save(REPORTS_DIR / "y_val.npy", Yva.numpy()); np.save(REPORTS_DIR / "y_test.npy", Yte.numpy())
        # ---- export (normalisation + softmax inside the graph)
        wrap = Export(m).eval(); dummy = torch.rand(1, 3, CLS_SIZE, CLS_SIZE) * 255
        torch.onnx.export(wrap, dummy, str(MODELS_DIR / f"{name}.onnx"), input_names=["image"], output_names=["probs"],
                          opset_version=17, dynamo=False)
        torch.save(m.state_dict(), MODELS_DIR / f"{name}_state.pt")
        import onnxruntime as ort
        o = ort.InferenceSession(str(MODELS_DIR / f"{name}.onnx"), providers=["CPUExecutionProvider"]).run(None, {"image": dummy.numpy()})[0]
        print(f"  [{name}] ONNX parity max|diff| = {np.abs(o - wrap(dummy).detach().numpy()).max():.2e}  | total {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()

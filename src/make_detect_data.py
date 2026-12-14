"""Build a YOLO-format single-class ('washer') detection dataset from the raw washer photos.

 * real photos      : the raw photos with their auto-found boxes + lighting variants / rotations
 * synthetic scenes : washer cut-outs pasted onto many different backgrounds (cardboard, wood, paper, mats,
                      noise textures ...), 1-3 washers per image, random size/rotation/lighting, + empty negatives
Splits are by source photo (cut-outs from validation photos only appear in validation images).

    python -m src.make_detect_data --raw "path/to/Samples" [--extra-raw more_dir]
"""
from __future__ import annotations
import argparse, glob, random, shutil
import cv2, numpy as np
from PIL import Image
from config import DETECT_DIR

Image.MAX_IMAGE_PIXELS = None
LONG = 640


# ----------------------------------------------------------------------------- locate washer in a raw photo
def _rough_center(img):
    h, w = img.shape[:2]
    s = 240.0 / max(h, w)
    sm = cv2.GaussianBlur(cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), (5, 5), 0)
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB)
    k = int(min(sm.shape[:2]) * 0.45) | 1
    bg = np.stack([cv2.medianBlur(lab[..., c], k) for c in range(3)], -1)
    d = np.clip(np.linalg.norm(lab.astype(np.float32) - bg.astype(np.float32), axis=-1) * 6, 0, 255).astype(np.uint8)
    thr, m = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if thr < 40: return None
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, ce = cv2.connectedComponentsWithStats(m)
    best, bs = None, 0
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if a < 0.0015 * m.size or a > 0.25 * m.size or not 0.45 < bw / max(bh, 1) < 2.2: continue
        dd = np.hypot((x + bw / 2) / m.shape[1] - .5, (y + bh / 2) / m.shape[0] - .5)
        if a / (1 + 4 * dd) > bs: best, bs = ((x + bw / 2) / s, (y + bh / 2) / s), a / (1 + 4 * dd)
    return best


def extract_washer(img):
    """-> dict(box=(x0,y0,x1,y1), cutout=RGBA patch) or None."""
    c = _rough_center(img)
    if c is None: return None
    h, w = img.shape[:2]; r = int(0.17 * max(h, w))
    cx, cy = int(c[0]), int(c[1])
    x0, y0, x1, y1 = max(cx - r, 0), max(cy - r, 0), min(cx + r, w), min(cy + r, h)
    roi = img[y0:y1, x0:x1]
    lab8 = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_RGB2LAB), (5, 5), 0)
    k = int(min(roi.shape[:2]) * 0.7) | 1
    bg = np.stack([cv2.medianBlur(lab8[..., c], k) for c in range(3)], -1).astype(np.float32)   # local background (handles gradients)
    d = np.clip(np.linalg.norm(lab8.astype(np.float32) - bg, axis=-1) * 6, 0, 255).astype(np.uint8)
    thr, m = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, st, ce = cv2.connectedComponentsWithStats(m)
    best, bs = None, 0
    for i in range(1, n):
        a = st[i, 4]
        if a < 60: continue
        dd = np.hypot(ce[i][0] - (cx - x0), ce[i][1] - (cy - y0))
        sc = a / (1 + dd / 20)
        if sc > bs: best, bs = i, sc
    if best is None: return None
    comp = (lbl == best).astype(np.uint8) * 255
    x, y, bw, bh = st[best][:4]
    if not 0.7 < bw / max(bh, 1) < 1.43: return None
    pad = 3
    X0, Y0, X1, Y1 = max(x - pad, 0), max(y - pad, 0), min(x + bw + pad, roi.shape[1]), min(y + bh + pad, roi.shape[0])
    alpha = cv2.GaussianBlur(cv2.dilate(comp, np.ones((3, 3), np.uint8)), (3, 3), 0)
    rgba = np.dstack([roi, alpha])[Y0:Y1, X0:X1]
    return dict(box=(x0 + x, y0 + y, x0 + x + bw, y0 + y + bh), cutout=rgba, mask_full=(x0, y0, comp))


def clean_background(img, ex):
    """Remove the washer from the photo (inpaint) -> plain background."""
    x0, y0, comp = ex["mask_full"]
    m = np.zeros(img.shape[:2], np.uint8); m[y0:y0 + comp.shape[0], x0:x0 + comp.shape[1]] = comp
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))
    sc = 0.5
    sm = cv2.resize(img, None, fx=sc, fy=sc); mm = cv2.resize(m, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
    out = cv2.inpaint(sm, mm, 5, cv2.INPAINT_TELEA)
    return cv2.resize(out, (img.shape[1], img.shape[0]))


# ----------------------------------------------------------------------------- backgrounds
def procedural_bg(rng, W, H):
    kind = rng.choice(["flat", "gradient", "wood", "noise", "mat", "paper", "dark"])
    base = np.array(rng.choice([[235, 235, 232], [200, 200, 205], [120, 120, 125], [60, 62, 66], [190, 160, 120], [150, 110, 70],
                                [90, 130, 95], [70, 100, 150], [210, 205, 190], [30, 30, 30]]), np.float32)
    base = np.clip(base + rng.normal(0, 12, 3), 0, 255)
    img = np.ones((H, W, 3), np.float32) * base
    if kind in ("gradient", "paper", "flat"):
        ang = rng.uniform(0, np.pi * 2); yy, xx = np.mgrid[0:H, 0:W]
        g = ((xx - W / 2) * np.cos(ang) + (yy - H / 2) * np.sin(ang)) / max(W, H)
        img *= (1 + g * rng.uniform(0.1, 0.5))[..., None]
    if kind == "wood":
        yy, xx = np.mgrid[0:H, 0:W]
        s = np.sin(yy / rng.uniform(3, 9) + 6 * cv2.GaussianBlur(rng.random((H, W)).astype(np.float32), (0, 0), 25))
        img *= (1 + 0.12 * s)[..., None]
    if kind == "mat":
        step = int(rng.integers(30, 80)); yy, xx = np.mgrid[0:H, 0:W]
        line = ((xx % step) < 2) | ((yy % step) < 2)
        img[line] = img[line] * 0.6 + 80
    n = sum(cv2.resize(rng.normal(0, a, (max(2, H // s), max(2, W // s))).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
            for s, a in ((2, 6), (8, 8), (32, 10)))
    img += n[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def photo_bg(rng, bgs, W, H):
    b = bgs[int(rng.integers(len(bgs)))]
    if rng.random() < 0.5: b = b[:, ::-1]
    if rng.random() < 0.5: b = np.rot90(b)
    h, w = b.shape[:2]; s = max(W / w, H / h) * rng.uniform(1.0, 1.8)
    b = cv2.resize(np.ascontiguousarray(b), None, fx=s, fy=s)
    y = int(rng.integers(0, b.shape[0] - H + 1)); x = int(rng.integers(0, b.shape[1] - W + 1))
    out = b[y:y + H, x:x + W].astype(np.float32)
    if rng.random() < 0.6:  # shift hue/colour so it looks like another surface
        out = out * rng.uniform(0.7, 1.2, 3)
    return np.clip(out, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- photometric
def photometric(img, rng, kind):
    x = img.astype(np.float32); H, W = x.shape[:2]
    if kind == "dim":
        x = 255 * (x / 255) ** rng.uniform(1.4, 2.0) * rng.uniform(0.4, 0.65); x += rng.normal(0, 3, x.shape) * np.sqrt(np.maximum(x, 1) / 40)
    elif kind == "bright":
        x = x * rng.uniform(1.1, 1.35) + 8
    elif kind == "harsh":
        x = (x - 128) * rng.uniform(1.3, 1.7) + 128
        a = rng.uniform(0, 6.28); yy, xx = np.mgrid[0:H, 0:W]
        d = (xx - W / 2) * np.cos(a) + (yy - H / 2) * np.sin(a)
        x *= (1 - rng.uniform(0.3, 0.55) / (1 + np.exp(-(d - rng.uniform(-.15, .15) * W) / 15)))[..., None]
        x += rng.normal(0, 8, x.shape)
    elif kind == "glare":
        yy, xx = np.mgrid[0:H, 0:W]; L = np.zeros((H, W), np.float32)
        for _ in range(int(rng.integers(1, 3))):
            cx, cy = rng.uniform(.25, .75) * W, rng.uniform(.25, .75) * H; s = rng.uniform(.02, .06) * min(W, H)
            L += np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
        x += np.clip(L, 0, 1)[..., None] * rng.uniform(100, 200)
    elif kind == "cast":
        x = x * np.array([rng.uniform(.85, 1.15), 1, rng.uniform(.85, 1.15)], np.float32)
    elif kind == "blur":
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.8, 2.2)) + rng.normal(0, 3, x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


KINDS = ["none", "none", "dim", "bright", "harsh", "glare", "cast", "blur"]


# ----------------------------------------------------------------------------- composing
def paste(canvas, cut, rng, placed, W, H):
    """Paste one random cut-out; returns box or None."""
    ph, pw = cut.shape[:2]
    for _ in range(12):
        diam = rng.uniform(0.07, 0.40) * min(W, H); s = diam / max(ph, pw)
        c = cv2.resize(cut, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        if rng.random() < .5: c = c[:, ::-1]
        ang = rng.uniform(0, 360); h, w = c.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1); n = int(np.ceil(np.hypot(h, w))) + 4
        M[0, 2] += n / 2 - w / 2; M[1, 2] += n / 2 - h / 2
        r = cv2.warpAffine(np.ascontiguousarray(c), M, (n, n), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        ys, xs = np.where(r[..., 3] > 100)
        if len(xs) < 20: continue
        bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        bw, bh = bx1 - bx0, by1 - by0
        if bw >= W - 4 or bh >= H - 4: continue
        px = int(rng.integers(0, W - bw)); py = int(rng.integers(0, H - bh))
        box = (px, py, px + bw, py + bh)
        if any(not (box[2] + 6 < b[0] or b[2] + 6 < box[0] or box[3] + 6 < b[1] or b[3] + 6 < box[1]) for b in placed): continue
        patch = r[by0:by1, bx0:bx1].astype(np.float32)
        rgb, a = patch[..., :3], (patch[..., 3:] / 255.0)
        rgb = np.clip(rgb * rng.uniform(.8, 1.2) + rng.uniform(-12, 12), 0, 255)
        # soft drop shadow
        sh = cv2.GaussianBlur(a[..., 0], (0, 0), max(1.5, bw / 25)); ox, oy = int(rng.integers(-4, 6)), int(rng.integers(2, 8))
        y0, y1, x0, x1 = py, py + bh, px, px + bw
        sy0, sy1, sx0, sx1 = max(y0 + oy, 0), min(y1 + oy, H), max(x0 + ox, 0), min(x1 + ox, W)
        if sy1 > sy0 and sx1 > sx0:
            s_ = sh[sy0 - (y0 + oy):sy1 - (y0 + oy), sx0 - (x0 + ox):sx1 - (x0 + ox)]
            canvas[sy0:sy1, sx0:sx1] *= (1 - 0.3 * s_)[..., None]
        canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1 - a) + rgb * a
        return box
    return None


def yolo_line(box, W, H):
    x0, y0, x1, y1 = box
    return f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"


def save(split, name, img, boxes):
    h, w = img.shape[:2]
    Image.fromarray(img).save(DETECT_DIR / "images" / split / f"{name}.jpg", quality=90)
    (DETECT_DIR / "labels" / split / f"{name}.txt").write_text("\n".join(yolo_line(b, w, h) for b in boxes))


def load_raw(path):
    im = Image.open(path); im.draft("RGB", (im.width // 4, im.height // 4)); im = im.convert("RGB")
    s = LONG / max(im.size)
    return np.asarray(im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", required=True, help="folders (searched recursively) or image files")
    ap.add_argument("--real", type=int, default=6, help="real-photo variants per photo")
    ap.add_argument("--synth", type=int, default=9, help="synthetic scenes per photo")
    ap.add_argument("--val-frac", type=float, default=0.17)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    files = []
    for r in a.raw:
        files += [r] if r.lower().endswith((".jpg", ".jpeg", ".png")) else sorted(glob.glob(f"{r}/**/*.jp*g", recursive=True) + glob.glob(f"{r}/**/*.png", recursive=True))
    if DETECT_DIR.exists(): shutil.rmtree(DETECT_DIR)
    for sp in ("train", "val"):
        (DETECT_DIR / "images" / sp).mkdir(parents=True); (DETECT_DIR / "labels" / sp).mkdir(parents=True)
    items = []
    for f in files:
        img = load_raw(f); ex = extract_washer(img)
        if ex is None: print("skip (no washer found):", f); continue
        items.append(dict(file=f, img=img, ex=ex, bg=clean_background(img, ex)))
    print(f"{len(items)}/{len(files)} photos usable")
    rs = random.Random(a.seed); idx = list(range(len(items))); rs.shuffle(idx)
    nval = max(3, round(len(items) * a.val_frac)); val_ids = set(idx[:nval])
    cnt = dict(train=0, val=0)
    for i, it in enumerate(items):
        sp = "val" if i in val_ids else "train"
        pool = [j for j in range(len(items)) if (j in val_ids) == (sp == "val")]
        rng = np.random.default_rng(a.seed * 1000 + i)
        # ---- real photo variants
        for v in range(a.real):
            img, box = it["img"], it["ex"]["box"]; H, W = img.shape[:2]
            k = int(rng.integers(0, 4)) if v else 0; flip = rng.random() < .5
            im = np.ascontiguousarray(np.rot90(img, k)); x0, y0, x1, y1 = box
            for _ in range(k):                                     # rot90 CCW: (x,y) -> (y, W-x)
                x0, y0, x1, y1 = y0, W - x1, y1, W - x0; W, H = H, W
            if flip: im = im[:, ::-1]; x0, x1 = W - x1, W - x0
            im = photometric(np.ascontiguousarray(im), rng, KINDS[v % len(KINDS)] if v else "none")
            save(sp, f"real_{i:03d}_{v}", im, [(x0, y0, x1, y1)]); cnt[sp] += 1
        # ---- synthetic scenes
        for v in range(a.synth):
            W, H = [(640, 480), (480, 640), (640, 640), (640, 360), (512, 384)][int(rng.integers(5))]
            r = rng.random()
            canvas = (photo_bg(rng, [items[j]["bg"] for j in pool], W, H) if r < 0.45 else procedural_bg(rng, W, H)).astype(np.float32)
            boxes = []; neg = rng.random() < 0.07
            for _ in range(0 if neg else int(rng.choice([1, 1, 1, 2, 3]))):
                cut = items[pool[int(rng.integers(len(pool)))]]["ex"]["cutout"]
                b = paste(canvas, cut, rng, boxes, W, H)
                if b: boxes.append(b)
            if not boxes and not neg: continue
            im = photometric(np.clip(canvas, 0, 255).astype(np.uint8), rng, KINDS[int(rng.integers(len(KINDS)))])
            save(sp, f"syn_{i:03d}_{v}", im, boxes); cnt[sp] += 1
    (DETECT_DIR / "washer.yaml").write_text(f"path: {DETECT_DIR}\ntrain: images/train\nval: images/val\nnames:\n  0: washer\n")
    print("images:", cnt, "->", DETECT_DIR)


if __name__ == "__main__":
    main()

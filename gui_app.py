"""Washer Inspector GUI - upload an image or use the live camera.  Needs only onnxruntime, opencv, numpy, pillow, tkinter.

    python gui_app.py
"""
from __future__ import annotations
import os, queue, threading, time, tkinter as tk
from collections import Counter, deque
from tkinter import ttk, filedialog, messagebox
import cv2, numpy as np
from PIL import Image, ImageOps, ImageTk
from config import DISPLAY_NAMES, GOOD_CLASS, TIME_BUDGET_S

Image.MAX_IMAGE_PIXELS = None
CW, CH = 640, 480
GREEN, RED, GREY = "#1e9e4a", "#d0302f", "#6b6b6b"
MODES = ["Auto (best model, fastest)", "Ensemble (all models, max 2 s)", "MobileNetV2", "ResNet50", "EfficientNetB0"]
MODE_KEY = dict(zip(MODES, ["auto", "ensemble", "mobilenet", "resnet50", "efficientnet"]))


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Washer Inspector"); self.geometry("1190x780"); self.minsize(1080, 720)
        self.insp = None; self.cap = None; self.live = False
        self.q: queue.Queue = queue.Queue(); self.lock = threading.Lock()
        self.latest = None; self.still = None; self.result = None; self.photo = None
        self.hist = deque(maxlen=5); self._busy = False; self.mode_key = "auto"
        self._ui(); self.status("Loading models ...")
        threading.Thread(target=self._load, daemon=True).start()
        self.after(30, self._tick); self.protocol("WM_DELETE_WINDOW", self._close)

    # ------------------------------------------------------------------ UI
    def _ui(self):
        self.sb = ttk.Label(self, anchor="w", relief="sunken"); self.sb.pack(side="bottom", fill="x")
        left = ttk.Frame(self); left.pack(side="left", fill="both", expand=True, padx=10, pady=10)
        self.canvas = tk.Canvas(left, width=CW, height=CH, bg="#111", highlightthickness=0); self.canvas.pack()
        bar = ttk.Frame(left); bar.pack(fill="x", pady=(10, 0))
        self.b_up = ttk.Button(bar, text="Upload image ...", command=self.upload, state="disabled"); self.b_up.pack(side="left")
        self.b_live = ttk.Button(bar, text="Start live camera", command=self.toggle_live, state="disabled"); self.b_live.pack(side="left", padx=6)
        ttk.Label(bar, text="Camera:").pack(side="left")
        self.cam = tk.StringVar(value="Camera 0")
        self.cam_list = ttk.Combobox(bar, textvariable=self.cam, values=["Camera 0"], state="readonly", width=13)
        self.cam_list.pack(side="left", padx=3)
        self.b_scan = ttk.Button(bar, text="Find cameras", command=self.find_cameras)
        self.b_scan.pack(side="left", padx=3)
        self.b_cap = ttk.Button(bar, text="Capture & analyze", command=self.capture, state="disabled"); self.b_cap.pack(side="left", padx=6)
        opt = ttk.LabelFrame(left, text="Options"); opt.pack(fill="x", pady=10)
        ttk.Label(opt, text="Model:").grid(row=0, column=0, padx=6, pady=6)
        self.mode = tk.StringVar(value=MODES[0])
        cb = ttk.Combobox(opt, textvariable=self.mode, values=MODES, state="readonly", width=32); cb.grid(row=0, column=1, padx=6)
        cb.bind("<<ComboboxSelected>>", self._mode_changed)
        ttk.Label(opt, text="Live preview uses the best model for speed. 'Capture & analyze' and uploads can use the full ensemble.",
                  foreground=GREY, wraplength=620).grid(row=1, column=0, columnspan=2, padx=6, pady=(0, 6), sticky="w")
        right = ttk.Frame(self); right.pack(side="right", fill="y", padx=(0, 12), pady=10)
        self.verdict = tk.Label(right, text="-", font=("Segoe UI", 24, "bold"), fg=GREY, width=20, anchor="w"); self.verdict.pack(anchor="w")
        self.info = tk.Label(right, text="", font=("Segoe UI", 11), fg="#222", anchor="w", justify="left"); self.info.pack(anchor="w")
        self.timing = tk.Label(right, text="", font=("Segoe UI", 10), fg=GREY, anchor="w"); self.timing.pack(anchor="w", pady=(0, 6))
        ttk.Label(right, text="Class probabilities", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(6, 2))
        self.bf = ttk.Frame(right); self.bf.pack(fill="x"); self.bars = {}
        ttk.Label(right, text="Per-model votes", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(12, 2))
        self.tree = ttk.Treeview(right, columns=("m", "p", "c"), show="headings", height=3)
        for c, t, w in (("m", "Model", 120), ("p", "Prediction", 130), ("c", "Confidence", 80)):
            self.tree.heading(c, text=t); self.tree.column(c, width=w)
        self.tree.pack(fill="x")
        ttk.Label(right, text="Crop the classifiers see", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(12, 2))
        self.cropv = tk.Label(right, bg="#111"); self.cropv.pack(anchor="w")

    def status(self, t): self.sb.config(text="  " + t)

    # ------------------------------------------------------------------ models
    def _load(self):
        try:
            from src.engine import Inspector
            self.q.put(("ready", Inspector()))
        except Exception as e:
            self.q.put(("fail", str(e)))

    def _key(self): return self.mode_key                     # plain str - safe to read from worker threads

    # ------------------------------------------------------------------ inputs
    def upload(self):
        p = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"), ("All", "*.*")])
        if not p: return
        if self.live: self.toggle_live()
        try: img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        except Exception as e: messagebox.showerror("Cannot open image", str(e)); return
        if max(img.size) > 1600:
            s = 1600 / max(img.size); img = img.resize((int(img.width * s), int(img.height * s)), Image.LANCZOS)
        self.still = np.asarray(img); self.result = None; self.status(f"Loaded {os.path.basename(p)}"); self._analyze(self.still, "ensemble" if self._key() == "auto" else self._key())

    def toggle_live(self):
        if self.live:
            self.live = False; self.b_live.config(text="Start live camera"); self.b_cap.config(state="disabled")
            time.sleep(0.15)
            if self.cap is not None: self.cap.release(); self.cap = None
            self.status("Live camera stopped"); return
        try:
            i = int(self.cam.get().rsplit(" ", 1)[-1])
        except ValueError:
            i = 0
        cap = self._open_camera(i)
        if cap is None:
            messagebox.showerror("Camera", f"Could not open camera {i}. Start the Iriun Webcam app on your phone and computer, then click Find cameras and try each listed camera.")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480); cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap, self.live, self.still, self.latest, self.result = cap, True, None, None, None; self.hist.clear()
        self.b_live.config(text="Stop live camera"); self.b_cap.config(state="normal"); self.status("Live camera running")
        threading.Thread(target=self._cam_loop, daemon=True).start(); threading.Thread(target=self._infer_loop, daemon=True).start()

    @staticmethod
    def _open_camera(index):
        # Iriun exposes the phone as a virtual webcam. On Windows it can be
        # available through either DirectShow or Media Foundation depending
        # on the installed driver, so try both before using OpenCV's default.
        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY) if os.name == "nt" else (cv2.CAP_ANY,)
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    return cap
            cap.release()
        return None

    def find_cameras(self):
        self.status("Searching camera indexes 0–10 ...")
        found = []
        for i in range(11):
            cap = self._open_camera(i)
            if cap is not None:
                found.append(f"Camera {i}")
                cap.release()
        if not found:
            found = ["Camera 0"]
            self.status("No camera found. Check that Iriun Webcam is running on both devices.")
        else:
            self.status(f"Found {len(found)} camera(s). Select the Iriun camera and start live mode.")
        self.cam_list.configure(values=found)
        self.cam.set(found[0])

    def _cam_loop(self):                                   # reads frames as fast as the camera delivers them
        while self.live and self.cap is not None:
            ok, f = self.cap.read()
            if ok:
                with self.lock: self.latest = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            else: time.sleep(0.01)

    def _infer_loop(self):                                 # detection + classification, independent of the GUI thread
        while self.live:
            with self.lock: fr = None if self.latest is None else self.latest.copy()
            if fr is None or self.insp is None: time.sleep(0.03); continue
            r = self.insp.predict(fr, self._key())
            self.q.put(("live", r)); time.sleep(0.04)

    def capture(self):
        with self.lock: fr = None if self.latest is None else self.latest.copy()
        if fr is None: return
        self.toggle_live(); self.still = fr; self.status("Frame captured - analysing ..."); self._analyze(fr, "ensemble" if self._key() == "auto" else self._key())

    def _analyze(self, img, mode):
        if self.insp is None or self._busy: return
        self._busy = True
        def w():
            try: self.q.put(("still", self.insp.predict(img, mode)))
            except Exception as e: self.q.put(("err", str(e)))
        threading.Thread(target=w, daemon=True).start()

    def _mode_changed(self, _e=None):
        self.mode_key = MODE_KEY[self.mode.get()]; self.hist.clear(); self._rerun()

    def _rerun(self):
        if self.still is not None and not self.live: self._analyze(self.still, "ensemble" if self._key() == "auto" else self._key())

    # ------------------------------------------------------------------ loop / drawing
    def _tick(self):
        try:
            while True:
                k, p = self.q.get_nowait()
                if k == "ready":
                    self.insp = p
                    self._bars(p.classes)
                    for b in (self.b_up, self.b_live): b.config(state="normal")
                    self.status("Models ready: detector + " + ", ".join(DISPLAY_NAMES[n] for n in p.available) + f"  |  best = {DISPLAY_NAMES[p.best]}")
                elif k == "fail": self.status("Models not found - see README"); messagebox.showwarning("Models", p)
                elif k == "live":
                    if self.live: self._show(p, live=True)
                elif k == "still": self._busy = False; self._show(p, live=False)
                elif k == "err": self._busy = False; self.status("Error: " + p)
        except queue.Empty:
            pass
        img = self.latest if self.live else self.still
        if img is not None: self._draw(img, self.result)
        self.after(30, self._tick)

    def _bars(self, classes):
        for c in classes:
            r = ttk.Frame(self.bf); r.pack(fill="x", pady=1); ttk.Label(r, text=c.replace("_", " "), width=14).pack(side="left")
            pb = ttk.Progressbar(r, length=170, maximum=100); pb.pack(side="left", padx=4); lb = ttk.Label(r, text="0%", width=5); lb.pack(side="left"); self.bars[c] = (pb, lb)

    def _draw(self, img, res):
        d = img.copy(); h, w = d.shape[:2]; t = max(2, w // 320)
        if res is not None and res.status == "ok":
            for det in res.detections:
                x0, y0, x1, y1 = map(int, det.box); col = (210, 48, 47) if det.is_defective else (30, 158, 74)
                cv2.rectangle(d, (x0, y0), (x1, y1), col, t)
                cv2.putText(d, f"{det.label.replace('_', ' ')} {det.confidence:.0%}", (x0, max(18, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w / 1100), col, t, cv2.LINE_AA)
        elif res is not None:
            cv2.putText(d, "No labeled defect detected", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, max(0.8, w / 700), (230, 200, 40), t + 1, cv2.LINE_AA)
        s = min(CW / w, CH / h); d = cv2.resize(d, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        self.photo = ImageTk.PhotoImage(Image.fromarray(d)); self.canvas.delete("all"); self.canvas.create_image(CW // 2, CH // 2, image=self.photo)

    def _show(self, r, live):
        from src.engine import pretty
        self.result = r
        self.timing.config(text=f"{r.elapsed:.2f} s  (budget {TIME_BUDGET_S:.0f} s)")
        if r.status != "ok":
            self.verdict.config(text="No washer detected", fg=GREY); self.info.config(text="Centre the washer in the frame and check the lighting.")
            self.tree.delete(*self.tree.get_children())
            for pb, lb in self.bars.values(): pb["value"] = 0; lb.config(text="0%")
            if not live: self.status("No labeled defect detected")
            return
        m = r.main
        if live:                                            # steady the live label: majority of the last 5 frames
            self.hist.append(m.label); lab, n = Counter(self.hist).most_common(1)[0]
            shown = lab if n >= 3 else m.label
        else: shown = m.label
        self.verdict.config(text=pretty(shown), fg=GREEN if shown == GOOD_CLASS else RED)
        extra = f"\n+ {len(r.detections) - 1} more defect region(s) found" if len(r.detections) > 1 else ""
        self.info.config(text=f"Class confidence {m.confidence:.1%}   |   P(defective) {m.p_defect:.1%}\nWasher/region confidence {m.det_conf:.0%}, model: {', '.join(DISPLAY_NAMES[n] for n in m.models_used)}{extra}")
        for c, (pb, lb) in self.bars.items(): v = m.probs.get(c, 0) * 100; pb["value"] = v; lb.config(text=f"{v:.0f}%")
        self.tree.delete(*self.tree.get_children())
        for n, pr in m.per_model.items(): top = max(pr, key=pr.get); self.tree.insert("", "end", values=(DISPLAY_NAMES[n], top.replace("_", " "), f"{pr[top]:.0%}"))
        if m.crop is not None: self._cp = ImageTk.PhotoImage(Image.fromarray(m.crop).resize((190, 190))); self.cropv.config(image=self._cp)
        if not live: self.status(f"Done in {r.elapsed:.2f} s")

    def _close(self):
        self.live = False
        if self.cap is not None: self.cap.release()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()

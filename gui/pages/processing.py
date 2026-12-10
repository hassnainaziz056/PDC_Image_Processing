"""Image Processing page: load / generate an image, pick an algorithm and run it
sequentially, in parallel, or both (with timing statistics and correctness)."""
from __future__ import annotations

import os
import tkinter as tk
from tkinter import filedialog, ttk

import engine as eng
import theme as T
from components.widgets import Card, ImagePane, ScrollFrame, Segmented, StatTile, error, labeled
from utils import image_utils as iu
from utils.metrics import fmt_pct, fmt_time, fmt_x, timing_stats

GEN_SIZES = ["256", "512", "1000", "2000", "4000", "8000"]


class ProcessingPage(tk.Frame):
    title = "Image Processing"
    subtitle = "Run any algorithm sequentially, with OpenMP, or both — and verify the output."

    def __init__(self, parent, app):
        super().__init__(parent, bg=T.BG)
        self.app = app
        self.engine = app.engine
        self.state = app.state
        self.param_vars = {}
        self.saved_params = {}
        self._build()
        self.state.on("image", self._on_image)

    # ------------------------------------------------------------ layout
    def _build(self):
        left = ScrollFrame(self, width=T.px(330))
        left.pack(side="left", fill="y", padx=(0, T.px(12)))
        col = left.inner

        # 1. input
        c = Card(col, "Input image", "Open a file, drag one onto the previews, or generate a "
                                     "synthetic test image.")
        c.pack(fill="x", pady=(0, 12))
        b = c.body
        row = tk.Frame(b, bg=T.SURFACE)
        row.pack(fill="x")
        ttk.Button(row, text=f"{T.icon('open')}  Open image…", command=self.open_image).pack(
            side="left", fill="x", expand=True)
        row2 = tk.Frame(b, bg=T.SURFACE)
        row2.pack(fill="x", pady=(8, 0))
        self.gen_size = tk.StringVar(value="2000")
        ttk.Combobox(row2, textvariable=self.gen_size, values=GEN_SIZES, width=7,
                     state="readonly").pack(side="left")
        ttk.Label(row2, text="px", style="CardMuted.TLabel").pack(side="left", padx=(4, 8))
        ttk.Button(row2, text="Generate test image", command=self.generate).pack(
            side="left", fill="x", expand=True)
        row3 = tk.Frame(b, bg=T.SURFACE)
        row3.pack(fill="x", pady=(8, 0))
        self.noise = tk.StringVar(value="5")
        ttk.Spinbox(row3, from_=1, to=50, increment=1, width=5, textvariable=self.noise).pack(
            side="left")
        ttk.Label(row3, text="%", style="CardMuted.TLabel").pack(side="left", padx=(4, 8))
        self.btn_noise = ttk.Button(row3, text="Add salt & pepper noise", command=self.add_noise)
        self.btn_noise.pack(side="left", fill="x", expand=True)
        self.btn_restore = ttk.Button(b, text="Restore original (remove noise)",
                                      command=self.restore)
        self.lbl_input = ttk.Label(b, text="No image loaded.", style="CardMuted.TLabel",
                                   wraplength=T.px(280), justify="left")
        self.lbl_input.pack(anchor="w", pady=(10, 0))

        # 2. algorithm
        c = Card(col, "Algorithm")
        c.pack(fill="x", pady=(0, 12))
        b = c.body
        self.algo = tk.StringVar(value=eng.ALGORITHMS[0].name)
        cb = ttk.Combobox(b, textvariable=self.algo, state="readonly",
                          values=[a.name for a in eng.ALGORITHMS])
        cb.pack(fill="x")
        cb.bind("<<ComboboxSelected>>", lambda e: self._algo_changed())
        self.lbl_desc = ttk.Label(b, text="", style="CardMuted.TLabel", wraplength=T.px(280),
                                  justify="left")
        self.lbl_desc.pack(anchor="w", pady=(8, 0))
        self.lbl_stages = ttk.Label(b, text="", style="CardMuted.TLabel", wraplength=T.px(280),
                                    justify="left", foreground=T.ACCENT)
        self.lbl_stages.pack(anchor="w", pady=(4, 0))
        self.param_frame = tk.Frame(b, bg=T.SURFACE)
        self.param_frame.pack(fill="x", pady=(10, 0))
        self.param_frame.grid_columnconfigure(0, weight=1)
        self.param_frame.grid_columnconfigure(1, weight=1)

        # 3. execution
        c = Card(col, "Execution", "Sequential = plain C++ loop (no OpenMP). Parallel = OpenMP "
                                   "row decomposition.")
        c.pack(fill="x", pady=(0, 12))
        b = c.body
        self.mode = tk.StringVar(value="compare")
        self.seg = Segmented(b, self.mode, [("compare", "Seq vs Parallel"),
                                            ("sequential", "Sequential"), ("parallel", "Parallel")],
                             command=self._mode_changed)
        self.seg.pack(fill="x", pady=(0, 10))
        g = tk.Frame(b, bg=T.SURFACE)
        g.pack(fill="x")
        g.grid_columnconfigure(0, weight=1)
        g.grid_columnconfigure(1, weight=1)
        self.threads = tk.StringVar(value=str(self.engine.max_threads))
        self.sp_threads = labeled(g, "OpenMP threads", lambda p: ttk.Spinbox(
            p, from_=1, to=256, textvariable=self.threads, width=6), 0, 0)
        self.schedule = tk.StringVar(value="static")
        self.cb_sched = labeled(g, "Schedule", lambda p: ttk.Combobox(
            p, textvariable=self.schedule, values=list(eng.SCHEDULE_NAMES), state="readonly",
            width=9), 0, 1)
        self.chunk = tk.StringVar(value="0")
        self.sp_chunk = labeled(g, "Chunk (0 = default)", lambda p: ttk.Spinbox(
            p, from_=0, to=100000, textvariable=self.chunk, width=6), 1, 0)
        self.reps = tk.StringVar(value="3")
        labeled(g, "Timed repetitions", lambda p: ttk.Spinbox(
            p, from_=1, to=100, textvariable=self.reps, width=6), 1, 1)
        self.warmup = tk.BooleanVar(value=True)
        ttk.Checkbutton(b, text="Untimed warm-up run first", variable=self.warmup,
                        style="Card.TCheckbutton").pack(anchor="w")

        self.btn_run = ttk.Button(col, text=f"{T.icon('play')}  Process image",
                                  style="Accent.TButton", command=self.run)
        self.btn_run.pack(fill="x", pady=(0, 6))
        self.btn_cancel = ttk.Button(col, text="Cancel", style="Danger.TButton",
                                     command=self.app.runner.cancel, state="disabled")
        self.btn_cancel.pack(fill="x", pady=(0, 12))

        # right side
        right = tk.Frame(self, bg=T.BG)
        right.pack(side="left", fill="both", expand=True)
        tiles = tk.Frame(right, bg=T.BG)
        tiles.pack(side="bottom", fill="x", pady=(12, 0))
        self.tiles = {}
        spec = [("seq", "Sequential", "clock", T.ACCENT), ("par", "Parallel", "clock", T.ACCENT),
                ("speedup", "Speedup", "spark", T.GOOD), ("eff", "Efficiency", "chip", T.WARN),
                ("match", "Correctness", "check", T.GOOD)]
        for i, (k, cap, ic, col_) in enumerate(spec):
            t = StatTile(tiles, cap, icon_name=ic, accent=col_)
            t.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 10, 0))
            tiles.grid_columnconfigure(i, weight=1, uniform="tiles")
            self.tiles[k] = t
        actions = tk.Frame(right, bg=T.BG)
        actions.pack(side="bottom", fill="x", pady=(T.px(8), 0))
        self.lbl_detail = tk.Label(right, text="", bg=T.BG, fg=T.TEXT_2, justify="left",
                                   anchor="w", font=(T.MONO, 8))
        self.lbl_detail.pack(side="bottom", fill="x", pady=(T.px(8), 0))
        # buttons are packed first so they keep their full width; the hint gets what is left
        self.btn_quality = ttk.Button(actions, text=f"{T.icon('quality')}  Analyse quality",
                                      command=self.to_quality, state="disabled")
        self.btn_quality.pack(side="right")
        self.btn_save = ttk.Button(actions, text=f"{T.icon('save')}  Save processed image…",
                                   command=self.save, state="disabled")
        self.btn_save.pack(side="right", padx=(0, T.px(8)))
        hint = tk.Label(actions, text="Times are measured inside C++ (std::chrono); speedup "
                                      "and efficiency use the medians.", bg=T.BG, fg=T.MUTED,
                        font=(T.FONT, 8), anchor="w", justify="left")
        hint.pack(side="left", fill="x", expand=True)
        hint.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(e.width - 4, 80)))

        views = tk.Frame(right, bg=T.BG)
        views.pack(side="top", fill="both", expand=True)
        hint = "Open or generate an image" + (
            "\nor drop an image file here" if self.app.dnd_enabled else "")
        self.pane_in = ImagePane(views, "Original", hint)
        self.pane_out = ImagePane(views, "Processed", "Run an algorithm to see the result")
        views.grid_rowconfigure(0, weight=1)
        views.grid_columnconfigure(0, weight=1, uniform="panes")
        views.grid_columnconfigure(1, weight=1, uniform="panes")
        self.pane_in.grid(row=0, column=0, sticky="nsew", padx=(0, T.px(5)))
        self.pane_out.grid(row=0, column=1, sticky="nsew", padx=(T.px(5), 0))
        for w in (self.pane_in.canvas, self.pane_out.canvas):
            self.app.register_drop(w, self.load_path)
        self._algo_changed()
        self._mode_changed()
        self._reset_tiles()

    # ------------------------------------------------------------ helpers
    @property
    def spec(self):
        return eng.ALGO_BY_NAME[self.algo.get()]

    def _algo_changed(self):
        self._store_params()
        spec = self.spec
        self.lbl_desc.config(text=spec.description)
        self.lbl_stages.config(text="Parallel structure: " + spec.stages)
        for w in self.param_frame.winfo_children():
            w.destroy()
        self.param_vars = {}
        if not spec.params:
            ttk.Label(self.param_frame, text="This algorithm has no parameters.",
                      style="CardMuted.TLabel").grid(row=0, column=0, sticky="w")
        saved = self.saved_params.get(spec.id, {})
        for i, p in enumerate(spec.params):
            var = tk.StringVar(value=_fmt_num(saved.get(p.key, p.default)))
            self.param_vars[p.key] = var
            labeled(self.param_frame, p.label, lambda parent, p=p, var=var: ttk.Spinbox(
                parent, from_=p.minimum, to=p.maximum, increment=p.step, textvariable=var,
                width=7), i // 2, i % 2)

    def _store_params(self):
        if self.param_vars and hasattr(self, "_last_spec"):
            self.saved_params[self._last_spec] = {k: v.get() for k, v in self.param_vars.items()}
        self._last_spec = self.spec.id

    def _mode_changed(self):
        par = self.mode.get() != "sequential"
        st = "normal" if par else "disabled"
        self.sp_threads.config(state=st)
        self.sp_chunk.config(state=st)
        self.cb_sched.config(state="readonly" if par else "disabled")

    def _reset_tiles(self):
        for k, t in self.tiles.items():
            t.set("—", "")
        self.lbl_detail.config(text="")

    def _int(self, var, name, lo, hi):
        try:
            v = float(var.get())
        except ValueError:
            raise ValueError(f"{name} must be a number.") from None
        if v != int(v):
            raise ValueError(f"{name} must be a whole number.")
        if not lo <= v <= hi:
            raise ValueError(f"{name} must be between {lo} and {hi}.")
        return int(v)

    def current_params(self):
        """Validated parameters of the selected algorithm (raises ValueError)."""
        return eng.normalize_params(self.spec, {k: v.get() for k, v in self.param_vars.items()})

    # ------------------------------------------------------------ input
    def open_image(self):
        if self.app.runner.busy:
            return
        path = filedialog.askopenfilename(parent=self, title="Open image",
                                          filetypes=iu.OPEN_TYPES)
        if path:
            self.load_path(path)

    def load_path(self, path):
        if self.app.runner.busy:
            self.app.set_status("Wait for the running job to finish.", "warn")
            return
        try:
            arr = iu.load_image(path)
        except ValueError as e:
            error(self, "Invalid image", str(e))
            self.app.set_status("Failed to load image.", "error")
            return
        self.app.set_input(arr, os.path.basename(path))

    def generate(self):
        n = int(self.gen_size.get())

        def work(ctx):
            ctx.progress(0.2, f"Generating {n}×{n} test image…")
            return eng.make_test_image(n)

        self.app.runner.submit("Generate image", work,
                               on_done=lambda arr: self.app.set_input(arr, f"Synthetic {n}×{n}"),
                               meta={"kind": "generate"})

    def add_noise(self):
        if self.state.image is None:
            return error(self, "No image", "Open or generate an image first.")
        try:
            amount = float(self.noise.get()) / 100
            if not 0 < amount <= 0.5:
                raise ValueError
        except ValueError:
            return error(self, "Invalid amount", "Noise amount must be between 1 and 50 %.")
        base = self.state.original_image if self.state.original_image is not None \
            else self.state.image
        name = self.state.image_name.split("  +")[0]
        noisy = self.engine.add_salt_pepper(base, amount, seed=7, threads=self.engine.max_threads)
        self.app.set_input(noisy, f"{name}  + {amount * 100:.0f}% salt & pepper", original=base)

    def restore(self):
        if self.state.original_image is not None:
            self.app.set_input(self.state.original_image, self.state.image_name.split("  +")[0])

    def _on_image(self):
        arr = self.state.image
        self.pane_out.clear("Run an algorithm to see the result")
        self._reset_tiles()
        self.btn_save.config(state="disabled")
        self.btn_quality.config(state="disabled")
        if arr is None:
            self.pane_in.clear()
            self.lbl_input.config(text="No image loaded.")
            return
        self.pane_in.set_image(arr, f"{arr.shape[1]} × {arr.shape[0]}")
        self.lbl_input.config(text=f"{self.state.image_name}\n{iu.describe(arr)}")
        if self.state.original_image is not None:
            self.btn_restore.pack(fill="x", pady=(8, 0), before=self.lbl_input)
        else:
            self.btn_restore.pack_forget()

    # ------------------------------------------------------------ run
    def run(self):
        if self.app.runner.busy:
            return
        img = self.state.image
        if img is None:
            return error(self, "No image", "Open an image or generate a test image first.")
        try:
            params = self.current_params()
            mode = self.mode.get()
            threads = self._int(self.threads, "Threads", 1, eng.MAX_THREADS)
            chunk = self._int(self.chunk, "Chunk size", 0, 10_000_000)
            reps = self._int(self.reps, "Repetitions", 1, 100)
        except ValueError as e:
            return error(self, "Invalid settings", str(e))
        spec = self.spec
        sched = eng.SCHEDULE_NAMES[self.schedule.get()]
        warm = 1 if self.warmup.get() else 0
        self._store_params()
        self.state.algo_params[spec.id] = params
        self.state.configured_threads = threads
        runs = []
        if mode in ("compare", "sequential"):
            runs.append(("seq", 0))
        if mode in ("compare", "parallel"):
            runs.append(("par", threads))
        total = len(runs) * (reps + warm)

        def work(ctx):
            out = {"times": {}, "serial": {}, "image": {}}
            done = 0
            for key, t in runs:
                buf = None
                label = "sequentially" if t == 0 else f"with {t} OpenMP threads"
                for i in range(warm + reps):
                    if ctx.cancelled():
                        raise eng.EngineCancelled()
                    tag = "warm-up" if i < warm else f"run {i - warm + 1}/{reps}"
                    ctx.progress(done / total, f"{spec.name} {label} · {tag}", 1 / total)
                    r = self.engine.run(img, spec.id, params, threads=t, schedule=sched,
                                        chunk=chunk, out=buf)
                    buf = r.image
                    if i >= warm:
                        out["times"].setdefault(key, []).append(r.seconds)
                        out["serial"].setdefault(key, []).append(r.serial_seconds)
                    done += 1
                out["image"][key] = buf
            if "seq" in out["image"] and "par" in out["image"]:
                cmp = self.engine.compare(out["image"]["seq"], out["image"]["par"], diff_map=False)
                out["match"] = (cmp.max_diff == 0, cmp.max_diff, cmp.changed_pixels)
            return out

        self._set_busy(True)
        meta = {"kind": "process", "algorithm": spec.name, "threads": threads if mode != "sequential" else 0,
                "schedule": self.schedule.get() if mode != "sequential" else "—"}
        self.app.runner.submit(f"Process · {spec.name}", work,
                               on_done=lambda r: self._done(r, spec, params, mode, threads, chunk),
                               on_error=self._failed, meta=meta)

    def _set_busy(self, busy):
        self.btn_run.config(state="disabled" if busy else "normal")
        self.btn_cancel.config(state="normal" if busy else "disabled")

    def _failed(self, err):
        self._set_busy(False)
        self.app.runner.default_error(err)

    def _done(self, r, spec, params, mode, threads, chunk):
        self._set_busy(False)
        times = r["times"]
        st = {k: timing_stats(v) for k, v in times.items()}
        out = r["image"].get("par", r["image"].get("seq"))
        sched = self.schedule.get()
        self.state.result = {
            "image": out, "seq_image": r["image"].get("seq"), "algorithm": spec.name,
            "params": params, "mode": mode, "threads": threads, "schedule": sched, "chunk": chunk,
            "stats": st, "input_name": self.state.image_name, "input": self.state.image,
        }
        h, w = out.shape[:2]
        self.pane_out.set_image(out, spec.name)
        self.btn_save.config(state="normal")
        self.btn_quality.config(state="normal")
        self._reset_tiles()
        lines = []
        if "seq" in st:
            s = st["seq"]
            self.tiles["seq"].set(fmt_time(s.median), f"median of {s.n} · ±{fmt_time(s.std)}")
            lines.append(_stat_line("Sequential", s))
        if "par" in st:
            p = st["par"]
            self.tiles["par"].set(fmt_time(p.median), f"{threads} threads · {sched} · "
                                                      f"median of {p.n}")
            lines.append(_stat_line(f"Parallel {threads}T", p))
        if "seq" in st and "par" in st:
            sp = st["seq"].median / st["par"].median
            eff = sp / threads
            self.tiles["speedup"].set(fmt_x(sp), "T_seq / T_par (medians)", T.GOOD if sp > 1 else T.BAD)
            self.tiles["eff"].set(fmt_pct(eff), "speedup / threads",
                                  T.GOOD if eff >= 0.6 else (T.WARN if eff >= 0.3 else T.BAD))
            ok, mx, changed = r["match"]
            if ok:
                self.tiles["match"].set("Identical",
                                        "parallel == sequential, every pixel", T.GOOD)
            else:
                self.tiles["match"].set("Differs", f"max |Δ| {mx}, {changed} px", T.BAD)
        else:
            self.tiles["speedup"].set("—", "needs Seq vs Parallel mode")
            self.tiles["eff"].set("—", "needs Seq vs Parallel mode")
            self.tiles["match"].set("—", "needs Seq vs Parallel mode")
        ser = r["serial"].get("seq") or r["serial"].get("par") or []
        if ser and max(ser) > 0:
            key = "seq" if "seq" in st else "par"
            med = sorted(ser)[len(ser) // 2]
            lines.append(f"Measured sequential section (hysteresis): {fmt_time(med)} = "
                         f"{med / st[key].median * 100:.1f}% of the {key} run")
        self.lbl_detail.config(text="\n".join(lines))
        msg = f"{spec.name} on {w}×{h} — " + ", ".join(
            f"{'sequential' if k == 'seq' else f'{threads} threads'} {fmt_time(v.median)}"
            for k, v in st.items())
        if "seq" in st and "par" in st:
            msg += f" → {st['seq'].median / st['par'].median:.2f}×"
        self.app.set_status(msg, "good")
        self.state.log(msg, "process")
        self.state.emit("result")

    # ------------------------------------------------------------ output
    def save(self):
        res = self.state.result
        if not res:
            return
        key = self.spec.key
        path = filedialog.asksaveasfilename(parent=self, title="Save processed image",
                                            defaultextension=".png",
                                            initialfile=f"processed_{key}.png",
                                            filetypes=iu.SAVE_TYPES)
        if not path:
            return
        try:
            iu.save_image(res["image"], path)
        except Exception as e:
            return error(self, "Save failed", str(e))
        self.app.set_status(f"Saved {path}", "good")
        self.state.log(f"Saved processed image to {os.path.basename(path)}")

    def to_quality(self):
        if self.state.result:
            self.app.pages["quality"].use_processing_result()
            self.app.navigate("quality")

    def on_show(self):
        pass


def _fmt_num(v):
    try:
        f = float(v)
        return str(int(f)) if f == int(f) else f"{f:g}"
    except (TypeError, ValueError):
        return str(v)


def _stat_line(label, s):
    return (f"{label:<12} min {fmt_time(s.min):>9} · mean {fmt_time(s.mean):>9} · "
            f"median {fmt_time(s.median):>9} · max {fmt_time(s.max):>9} · "
            f"σ {fmt_time(s.std):>8}")

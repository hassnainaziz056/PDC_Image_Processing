"""Image Quality Analysis page: MSE / PSNR, histograms, difference heatmap and a
before/after comparison viewer with zoom and pixel inspection."""
from __future__ import annotations

import math
import os
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np

import engine as eng
import theme as T
from components.compare_viewer import CompareViewer
from components.widgets import Card, ChartPanel, Segmented, StatTile, Table, error
from utils import charts
from utils import image_utils as iu
from utils.metrics import format_psnr, psnr_from_mse

NOTE = ("PSNR and MSE measure how far image B is from reference image A. They are meaningful "
        "when B is supposed to reproduce A — e.g. parallel vs sequential output (expect "
        "MSE 0, PSNR ∞) or a denoised image vs the clean original. For filters that "
        "intentionally change the image (edges, blur, negative) a low PSNR is expected and is "
        "not a quality score.")
HEAT_MAX = 1200


class QualityPage(tk.Frame):
    title = "Image Quality Analysis"
    subtitle = "Compare a reference image A with image B: error metrics, histograms and differences."

    def __init__(self, parent, app):
        super().__init__(parent, bg=T.BG)
        self.app = app
        self.engine = app.engine
        self.state = app.state
        self.a = self.b = None
        self.names = ("A", "B")
        self.analysis = None
        self._build()

    def _build(self):
        bar = Card(self, padding=12)
        bar.pack(fill="x")
        b = bar.body
        ttk.Button(b, text=f"{T.icon('image')}  Original vs processed result",
                   command=self.use_processing_result).pack(side="left")
        ttk.Button(b, text="Parallel vs sequential output",
                   command=self.use_seq_vs_par).pack(side="left", padx=(8, 0))
        ttk.Button(b, text="Load A…", command=lambda: self.load("a")).pack(side="left",
                                                                            padx=(16, 0))
        ttk.Button(b, text="Load B…", command=lambda: self.load("b")).pack(side="left",
                                                                            padx=(8, 0))
        ttk.Button(b, text="Swap A/B", command=self.swap).pack(side="left", padx=(8, 0))
        den = tk.Frame(bar, bg=T.SURFACE)
        den.pack(fill="x", padx=T.px(12), pady=(0, T.px(10)))
        ttk.Label(den, text="Denoising test:", style="CardMuted.TLabel").pack(side="left")
        self.noise = tk.StringVar(value="5")
        ttk.Spinbox(den, from_=1, to=40, width=4, textvariable=self.noise).pack(side="left",
                                                                                padx=(6, 2))
        ttk.Label(den, text="% noise, median", style="CardMuted.TLabel").pack(side="left")
        self.msize = tk.StringVar(value="3")
        ttk.Spinbox(den, from_=3, to=15, increment=2, width=4, textvariable=self.msize).pack(
            side="left", padx=(6, 8))
        ttk.Button(den, text="Run denoising test", style="Accent.TButton",
                   command=self.denoise).pack(side="left")
        ttk.Label(den, text="adds noise to the clean input, removes it with the parallel median "
                            "filter and reports PSNR before / after",
                  style="CardMuted.TLabel").pack(side="left", padx=(T.px(10), 0))

        tiles = tk.Frame(self, bg=T.BG)
        tiles.pack(fill="x", pady=(12, 0))
        self.t_mse = StatTile(tiles, "MSE", icon_name="layers")
        self.t_psnr = StatTile(tiles, "PSNR", icon_name="spark", accent=T.GOOD)
        self.t_max = StatTile(tiles, "Max |A − B|", icon_name="warn", accent=T.WARN)
        self.t_changed = StatTile(tiles, "Pixels changed", icon_name="image", accent=T.WARN)
        for i, t in enumerate((self.t_mse, self.t_psnr, self.t_max, self.t_changed)):
            t.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 10, 0))
            tiles.grid_columnconfigure(i, weight=1, uniform="q")
        self.lbl_pair = tk.Label(self, text="No images selected.", bg=T.BG, fg=T.TEXT_2,
                                 anchor="w", font=(T.FONT, 9))
        self.lbl_pair.pack(fill="x", pady=(8, 0))
        note = tk.Label(self, text="ⓘ  " + NOTE, bg=T.BG, fg=T.MUTED, anchor="w", justify="left",
                 wraplength=T.px(1100), font=(T.FONT, 8))
        note.pack(fill="x", pady=(2, 0))
        note.bind("<Configure>", lambda e: e.widget.configure(wraplength=max(e.width - 8, 80)))

        body = Card(self, padding=8)
        body.pack(fill="both", expand=True, pady=(10, 0))
        self.nb = ttk.Notebook(body.body)
        self.nb.pack(fill="both", expand=True)

        # viewer tab
        vf = tk.Frame(self.nb, bg=T.SURFACE)
        tb = tk.Frame(vf, bg=T.SURFACE)
        tb.pack(fill="x", pady=(6, 6))
        self.view_mode = tk.StringVar(value="slider")
        Segmented(tb, self.view_mode, [("slider", "Before / after"), ("a", "A only"),
                                       ("b", "B only")],
                  command=lambda: self.viewer.set_mode(self.view_mode.get())).pack(side="left")
        for txt, cmd in (("Fit", lambda: self.viewer.fit()), ("1:1", lambda: self.viewer.actual_size()),
                         ("−", lambda: self.viewer.zoom_by(0.8)),
                         ("+", lambda: self.viewer.zoom_by(1.25))):
            ttk.Button(tb, text=txt, style="Small.TButton", command=cmd).pack(side="left",
                                                                              padx=(6, 0))
        self.lbl_pixel = tk.Label(tb, text="Hover to inspect pixels · wheel = zoom · "
                                           "drag = pan · drag the handle = slider",
                                  bg=T.SURFACE, fg=T.MUTED, font=(T.MONO, 9), anchor="e")
        self.lbl_pixel.pack(side="left", fill="x", expand=True, padx=(T.px(12), 0))
        self.viewer = CompareViewer(vf, on_inspect=self._inspect)
        self.viewer.pack(fill="both", expand=True)
        self.nb.add(vf, text="Comparison viewer")

        self.p_heat = ChartPanel(self.nb, figsize=(7, 4))
        self.nb.add(self.p_heat, text="Difference heatmap")
        self.p_hist = ChartPanel(self.nb, figsize=(7, 4))
        self.nb.add(self.p_hist, text="Histograms")
        tf = tk.Frame(self.nb, bg=T.SURFACE)
        self.table = Table(tf, [("ch", "Channel", 100, "w"), ("mse", "MSE", 120, "e"),
                                ("psnr", "PSNR", 140, "e"), ("ma", "Mean A", 90, "e"),
                                ("mb", "Mean B", 90, "e")], height=6)
        self.table.pack(fill="both", expand=True, padx=8, pady=8)
        self.nb.add(tf, text="Per-channel metrics")
        self._draw_empty()

    # ------------------------------------------------------------ sources
    def use_processing_result(self):
        r = self.state.result
        if not r:
            return error(self, "No result", "Process an image on the Image Processing page first.")
        self.set_pair(r["input"], r["image"], ("Original", f"{r['algorithm']} output"))

    def use_seq_vs_par(self):
        r = self.state.result
        if not r or r.get("seq_image") is None or r["mode"] != "compare":
            return error(self, "No comparison", "Run the Image Processing page in "
                                                "“Seq vs Parallel” mode first.")
        self.set_pair(r["seq_image"], r["image"], ("Sequential output",
                                                   f"Parallel output ({r['threads']}T)"))

    def load(self, which):
        path = filedialog.askopenfilename(parent=self, title=f"Load image {which.upper()}",
                                          filetypes=iu.OPEN_TYPES)
        if not path:
            return
        try:
            arr = iu.load_image(path)
        except ValueError as e:
            return error(self, "Invalid image", str(e))
        name = os.path.basename(path)
        if which == "a":
            self.set_pair(arr, self.b, (name, self.names[1]))
        else:
            self.set_pair(self.a, arr, (self.names[0], name))

    def swap(self):
        if self.a is not None and self.b is not None:
            self.set_pair(self.b, self.a, (self.names[1], self.names[0]))

    def denoise(self):
        base = self.state.original_image if self.state.original_image is not None \
            else self.state.image
        if base is None:
            return error(self, "No image", "Open or generate an image first (Image Processing).")
        try:
            amount = float(self.noise.get()) / 100
            msize = int(self.msize.get())
            if not 0 < amount <= 0.4:
                raise ValueError("Noise must be 1-40 %.")
            eng.normalize_params(eng.FILTER_MEDIAN, {"median_size": msize})
        except ValueError as e:
            return error(self, "Invalid settings", str(e) if str(e) else "Enter numbers.")
        threads = self.engine.max_threads

        def work(ctx):
            ctx.progress(0.1, "Adding salt-and-pepper noise…")
            noisy = self.engine.add_salt_pepper(base, amount, seed=11, threads=threads)
            ctx.progress(0.3, f"Median {msize}×{msize} with {threads} threads…", 0.5)
            den = self.engine.run(noisy, eng.FILTER_MEDIAN, {"median_size": msize},
                                  threads=threads).image
            ctx.progress(0.85, "Computing PSNR…")
            c1 = self.engine.compare(base, noisy, threads=threads, diff_map=False)
            c2 = self.engine.compare(base, den, threads=threads, diff_map=False)
            return noisy, den, c1.mse, c2.mse

        def done(res):
            noisy, den, m1, m2 = res
            p1, p2 = psnr_from_mse(m1), psnr_from_mse(m2)
            self.set_pair(base, den, ("Clean original", f"Median {msize}×{msize} denoised"))
            msg = (f"Denoising: PSNR noisy {format_psnr(p1)} → denoised {format_psnr(p2)} "
                   f"({p2 - p1:+.2f} dB) for {amount * 100:.0f}% salt & pepper noise")
            self.app.set_status(msg, "good")
            self.state.log(msg, "process")
            self.lbl_pair.config(text=self.lbl_pair.cget("text") + "   |   " + msg)

        self.app.runner.submit("Denoising test", work, on_done=done,
                               meta={"kind": "quality", "algorithm": "Median Filter",
                                     "threads": threads, "schedule": "static"})

    # ------------------------------------------------------------ analysis
    def set_pair(self, a, b, names):
        if self.app.runner.busy:
            # never show metrics of one pair under the labels of another
            self.app.set_status("Image comparison not changed: another job is running.", "warn")
            return
        if a is not None and b is not None:
            if a.shape[:2] != b.shape[:2]:
                return error(self, "Size mismatch",
                             f"Images must have the same dimensions to be compared "
                             f"(A: {a.shape[1]}×{a.shape[0]}, B: {b.shape[1]}×"
                             f"{b.shape[0]}). Images are never resized automatically.")
            b = iu.match_layout(a, b)
        self.a, self.b, self.names = a, b, names
        if a is None or b is None:
            self.viewer.set_images(a if a is not None else b, None, names)
            self.lbl_pair.config(text=f"A: {names[0] if a is not None else '—'}   "
                                      f"B: {names[1] if b is not None else '—'}")
            return
        self.viewer.set_images(a, b, names)
        threads = self.engine.max_threads

        def work(ctx):
            ctx.progress(0.1, "Comparing images…")
            cmp = self.engine.compare(a, b, threads=threads, diff_map=True)
            ctx.progress(0.5, "Computing histograms…")
            ha, hb = self.engine.histogram(a, threads), self.engine.histogram(b, threads)
            la = lb = None
            if a.ndim == 3:
                ga = self.engine.run(a, eng.FILTER_GRAYSCALE, threads=threads).image
                gb = self.engine.run(b, eng.FILTER_GRAYSCALE, threads=threads).image
                la = self.engine.histogram(ga, threads)[0]
                lb = self.engine.histogram(gb, threads)[0]
            else:
                la, lb = ha[0], hb[0]
            heat = _block_max(cmp.diff_map, HEAT_MAX)
            return cmp, ha, hb, la, lb, heat

        self.app.runner.submit("Quality analysis", work, on_done=self._show,
                               meta={"kind": "quality", "algorithm": "MSE / PSNR / histogram",
                                     "threads": threads, "schedule": "static"})

    def _show(self, res):
        cmp, ha, hb, la, lb, heat = res
        self.analysis = res
        a = self.a
        h, w = a.shape[:2]
        psnr = psnr_from_mse(cmp.mse)
        self.t_mse.set(f"{cmp.mse:.3f}", "mean squared error (all channels)")
        self.t_psnr.set(format_psnr(psnr).replace(" (identical)", ""),
                        "identical images" if math.isinf(psnr) else "peak 255",
                        T.GOOD if math.isinf(psnr) or psnr > 30 else T.TEXT)
        self.t_max.set(str(cmp.max_diff), "largest per-sample difference (0-255)",
                       T.GOOD if cmp.max_diff == 0 else T.WARN)
        self.t_changed.set(f"{cmp.changed_pixels / cmp.total_pixels * 100:.2f}%",
                           f"{cmp.changed_pixels:,} of {cmp.total_pixels:,} pixels")
        self.lbl_pair.config(text=f"A (reference): {self.names[0]}   ↔   B: {self.names[1]}"
                                  f"   ·   {w}×{h}, {iu.channels_of(a)} channel(s)")
        labels = ["Gray"] if a.ndim == 2 else ["Red", "Green", "Blue", "Alpha"]
        rows = []
        mse_c = cmp.mse_per_channel
        for i, lab in enumerate(labels[:len(mse_c)]):
            ma = float((np.arange(256) * ha[i]).sum() / max(ha[i].sum(), 1))
            mb = float((np.arange(256) * hb[i]).sum() / max(hb[i].sum(), 1))
            rows.append(((lab, f"{mse_c[i]:.4f}", format_psnr(psnr_from_mse(mse_c[i])),
                          f"{ma:.2f}", f"{mb:.2f}"), ()))
        self.table.set_rows(rows)
        names = self.names

        def draw_heat(fig, th):
            ax = fig.add_subplot(111)
            charts.style_axes(ax, th, "")
            ax.set_title("|A − B| per pixel (max over channels)", color=th["text"], fontsize=10,
                         fontweight="bold", loc="center")
            vmax = max(int(cmp.max_diff), 1)
            im = ax.imshow(heat, cmap="inferno", vmin=0, vmax=vmax, interpolation="nearest")
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            from mpl_toolkits.axes_grid1 import make_axes_locatable
            cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.08)
            cb = fig.colorbar(im, cax=cax)       # colorbar stays attached to the image
            cb.ax.tick_params(colors=th["muted"], labelsize=7)
            cb.outline.set_edgecolor(th["grid"])
            if cmp.max_diff == 0:
                ax.text(0.5, 0.5, "No differences — images are identical",
                        transform=ax.transAxes, ha="center", va="center", color="#ffffff",
                        fontsize=11, fontweight="bold")
            if heat.shape != cmp.diff_map.shape:
                # figure-level note: a long x-label would distort the square image layout
                fig.text(0.01, 0.01, f"Display reduced to {heat.shape[1]}×{heat.shape[0]} by "
                                     "block maximum (no differences hidden)",
                         color=th["muted"], fontsize=7.5, ha="left", va="bottom")

        def draw_hist(fig, th):
            ax1 = fig.add_subplot(221)
            ax2 = fig.add_subplot(222)
            ax3 = fig.add_subplot(212)
            charts.plot_histograms(ax1, th, ha, f"A: {names[0]}"[:40])
            charts.plot_histograms(ax2, th, hb, f"B: {names[1]}"[:40])
            charts.plot_luma_histograms(ax3, th, la, lb, "A", "B")

        self.p_heat.draw(draw_heat)
        self.p_hist.draw(draw_hist)

    def _draw_empty(self):
        for p, title in ((self.p_heat, "Difference heatmap"), (self.p_hist, "Histograms")):
            p.draw(lambda fig, th, t=title: charts.empty_state(
                fig.add_subplot(111), th, t, "Select or load two images to analyse."))

    def _inspect(self, x, y, va, vb):
        if x is None:
            self.lbl_pixel.config(text="")
            return
        def fmt(v):
            v = np.atleast_1d(v)
            return "(" + ",".join(f"{int(c):3d}" for c in v) + ")"
        txt = f"x={x:<5} y={y:<5} A {fmt(va)}"
        if vb is not None:
            d = int(np.max(np.abs(np.atleast_1d(va).astype(int) - np.atleast_1d(vb).astype(int))))
            txt += f"  B {fmt(vb)}  |Δ|={d}"
        self.lbl_pixel.config(text=txt, fg=T.TEXT_2)

    def on_show(self):
        if self.a is None and self.state.result and not self.app.runner.busy:
            self.use_processing_result()


def _block_max(dmap, max_side):
    """Reduce a difference map for display with block maximum (keeps every non-zero)."""
    h, w = dmap.shape
    f = int(np.ceil(max(h, w) / max_side))
    if f <= 1:
        return dmap
    H, W = (h + f - 1) // f * f, (w + f - 1) // f * f
    pad = np.zeros((H, W), dtype=dmap.dtype)
    pad[:h, :w] = dmap
    return pad.reshape(H // f, f, W // f, f).max(axis=(1, 3))

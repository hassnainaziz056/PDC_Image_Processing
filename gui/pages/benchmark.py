"""Performance Benchmark page: thread-scaling experiments with full statistics,
six performance charts and a dedicated Amdahl's-law analysis tab."""
from __future__ import annotations

import math
import os
import tkinter as tk
from tkinter import filedialog, ttk

import engine as eng
import theme as T
from components.widgets import Card, ChartPanel, ScrollFrame, Table, error, labeled, save_figure
from core import benchmark as B
from utils import charts
from utils.metrics import amdahl_limit, amdahl_speedup, fmt_pct, fmt_time, fmt_x

SIZES = [512, 1000, 2000, 4000, 8000]
COLUMNS = [("algo", "Algorithm", 150, "w"), ("image", "Image", 80, "center"),
           ("threads", "Threads", 60, "center"), ("sched", "Schedule", 70, "center"),
           ("median", "Median", 78, "e"), ("mean", "Mean", 78, "e"), ("min", "Min", 78, "e"),
           ("max", "Max", 78, "e"), ("std", "Std", 70, "e"), ("speedup", "Speedup", 66, "e"),
           ("eff", "Efficiency", 72, "e"), ("ok", "Output", 60, "center")]
TABS = [("time", "Execution time", charts.plot_time_vs_threads),
        ("speedup", "Speedup", charts.plot_speedup),
        ("eff", "Efficiency", charts.plot_efficiency),
        ("seqpar", "Sequential vs parallel", charts.plot_seq_vs_par),
        ("size", "Image size", charts.plot_size_vs_time)]


def measurement_row(exp, m):
    st = m.stats
    seq = m.is_sequential
    vals = (m.algorithm, m.image, "Seq" if seq else m.threads,
            "—" if seq else f"{m.schedule}/{m.chunk or 'def'}",
            fmt_time(st.median), fmt_time(st.mean), fmt_time(st.min), fmt_time(st.max),
            fmt_time(st.std), "1.00×" if seq else fmt_x(exp.speedup(m)),
            "—" if seq else fmt_pct(exp.efficiency(m)),
            "—" if seq else ("✓ same" if m.correct else "✗ DIFF"))
    return vals


class BenchmarkPage(tk.Frame):
    title = "Performance Benchmark"
    subtitle = ("Thread-scaling experiments: sequential baseline vs OpenMP thread counts, "
                "with warm-up, repetitions and full statistics.")

    def __init__(self, parent, app):
        super().__init__(parent, bg=T.BG)
        self.app = app
        self.engine = app.engine
        self.state = app.state
        self.exp = None
        self._dirty = set()
        self._build()
        self.state.on("experiment", self._on_experiment)
        self.state.on("image", self._update_estimate)

    # ------------------------------------------------------------ layout
    def _build(self):
        side = ScrollFrame(self, width=T.px(300))
        side.pack(side="left", fill="y", padx=(0, T.px(12)))
        col = side.inner

        # algorithms
        c = Card(col, "Algorithms", "Parameters come from the Image Processing page "
                                    "(defaults if unchanged).")
        c.pack(fill="x", pady=(0, T.px(10)))
        self.algo_vars = {}
        for i, a in enumerate(eng.ALGORITHMS):
            v = tk.BooleanVar(value=a.id == eng.FILTER_GAUSS)
            v.trace_add("write", lambda *x: self._update_estimate())
            self.algo_vars[a.id] = v
            ttk.Checkbutton(c.body, text=a.name, variable=v, style="Card.TCheckbutton").grid(
                row=i // 2, column=i % 2, sticky="w", padx=(0, T.px(8)))

        # sizes
        c = Card(col, "Images", "Synthetic RGB N×N test images, and/or the loaded image.")
        c.pack(fill="x", pady=(0, T.px(10)))
        self.size_vars = {}
        for i, n in enumerate(SIZES):
            v = tk.BooleanVar(value=n in (1000, 2000))
            v.trace_add("write", lambda *x: self._update_estimate())
            self.size_vars[n] = v
            ttk.Checkbutton(c.body, text=str(n), variable=v, style="Card.TCheckbutton").grid(
                row=0 if i < 3 else 1, column=i % 3, sticky="w", padx=(0, T.px(8)))
        self.custom_sizes = tk.StringVar(value="")
        self.custom_sizes.trace_add("write", lambda *x: self._update_estimate())
        row = tk.Frame(c.body, bg=T.SURFACE)
        row.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(T.px(4), 0))
        ttk.Label(row, text="Custom sizes", style="CardMuted.TLabel").pack(side="left")
        ttk.Entry(row, textvariable=self.custom_sizes, width=12).pack(side="left", padx=(6, 0),
                                                                     fill="x", expand=True)
        self.use_loaded = tk.BooleanVar(value=False)
        self.use_loaded.trace_add("write", lambda *x: self._update_estimate())
        self.chk_loaded = ttk.Checkbutton(c.body, text="Loaded image", variable=self.use_loaded,
                                          style="Card.TCheckbutton")
        self.chk_loaded.grid(row=3, column=0, columnspan=3, sticky="w", pady=(T.px(4), 0))

        # parallel settings + measurement
        c = Card(col, "OpenMP & measurement")
        c.pack(fill="x", pady=(0, T.px(10)))
        g = c.body
        g.grid_columnconfigure(0, weight=1)
        g.grid_columnconfigure(1, weight=1)
        self.threads = tk.StringVar(value=",".join(
            map(str, B.default_thread_counts(self.engine.max_threads))))
        self.threads.trace_add("write", lambda *x: self._update_estimate())
        ent = labeled(g, "Thread counts (comma separated)",
                      lambda p: ttk.Entry(p, textvariable=self.threads), 0, 0)
        ent.master.grid(columnspan=2)
        self.schedule = tk.StringVar(value="static")
        labeled(g, "Schedule", lambda p: ttk.Combobox(p, textvariable=self.schedule,
                                                      values=list(eng.SCHEDULE_NAMES),
                                                      state="readonly", width=9), 1, 0)
        self.chunk = tk.StringVar(value="0")
        labeled(g, "Chunk (0 = default)", lambda p: ttk.Spinbox(
            p, from_=0, to=100000, textvariable=self.chunk, width=7), 1, 1)
        self.reps = tk.StringVar(value="5")
        self.reps.trace_add("write", lambda *x: self._update_estimate())
        labeled(g, "Timed repetitions", lambda p: ttk.Spinbox(
            p, from_=1, to=100, textvariable=self.reps, width=6), 2, 0)
        self.warmup = tk.StringVar(value="1")
        self.warmup.trace_add("write", lambda *x: self._update_estimate())
        labeled(g, "Warm-up runs", lambda p: ttk.Spinbox(
            p, from_=0, to=10, textvariable=self.warmup, width=6), 2, 1)
        self.basis = tk.StringVar(value="median")
        cb = labeled(g, "Speedup / efficiency basis", lambda p: ttk.Combobox(
            p, textvariable=self.basis, values=list(B.BASES), state="readonly", width=8), 3, 0)
        cb.master.grid(columnspan=2)
        cb.bind("<<ComboboxSelected>>", lambda e: self._basis_changed())

        self.lbl_est = ttk.Label(col, text="", style="Sub.TLabel")
        self.lbl_est.pack(anchor="w", pady=(0, T.px(6)))
        self.btn_run = ttk.Button(col, text=f"{T.icon('play')}  Run benchmark",
                                  style="Accent.TButton", command=self.run)
        self.btn_run.pack(fill="x")
        self.btn_stop = ttk.Button(col, text="Stop", style="Danger.TButton",
                                   command=self.app.runner.cancel, state="disabled")
        self.btn_stop.pack(fill="x", pady=(T.px(6), T.px(10)))
        row = tk.Frame(col, bg=T.BG)
        row.pack(fill="x", pady=(0, T.px(10)))
        for i, (txt, cmd) in enumerate((("Export CSV…", self.export_csv),
                                        ("Save graphs…", self.save_graphs),
                                        ("Load saved…", self.load_saved))):
            ttk.Button(row, text=txt, style="Small.TButton", command=cmd).grid(
                row=0, column=i, sticky="ew", padx=(0 if i == 0 else T.px(4), 0))
            row.grid_columnconfigure(i, weight=1)

        # results + charts
        right = Card(self, padding=10)
        right.pack(side="left", fill="both", expand=True)
        self.lbl_best = tk.Label(right.body, text="No results yet — configure an "
                                                  "experiment and press Run benchmark.",
                                 bg=T.SURFACE, fg=T.TEXT_2, font=(T.FONT, 9), anchor="w",
                                 justify="left", wraplength=T.px(900))
        self.lbl_best.pack(fill="x", pady=(0, T.px(6)))
        top = tk.Frame(right.body, bg=T.SURFACE)
        top.pack(fill="x", pady=(0, T.px(4)))
        ttk.Label(top, text="Charts show", style="CardMuted.TLabel").pack(side="left")
        self.filter = tk.StringVar(value="All algorithms")
        self.cb_filter = ttk.Combobox(top, textvariable=self.filter, state="readonly", width=24,
                                      values=["All algorithms"])
        self.cb_filter.pack(side="left", padx=6)
        self.cb_filter.bind("<<ComboboxSelected>>", lambda e: self._redraw_all())
        ttk.Button(top, text="Save this chart…", style="Small.TButton",
                   command=self.save_current).pack(side="right")
        self.nb = ttk.Notebook(right.body)
        self.nb.pack(fill="both", expand=True)
        tf = tk.Frame(self.nb, bg=T.SURFACE)
        self.table = Table(tf, COLUMNS, height=12)
        self.table.pack(fill="both", expand=True, pady=(T.px(6), 0))
        self.nb.add(tf, text="Results table")
        self.panels = {}
        for key, label, fn in TABS:
            p = ChartPanel(self.nb, figsize=(6.5, 4))
            self.nb.add(p, text=label)
            self.panels[key] = (p, fn)
        self._build_amdahl_tab()
        self.nb.bind("<<NotebookTabChanged>>", lambda e: self._redraw_visible())
        self._update_estimate()
        self._redraw_all()

    def _tab_key(self):
        """'table', a chart key from TABS, or 'amdahl' for the selected notebook tab."""
        try:
            idx = self.nb.index(self.nb.select())
        except tk.TclError:
            return None
        if idx == 0:
            return "table"
        return TABS[idx - 1][0] if idx - 1 < len(TABS) else "amdahl"

    def _build_amdahl_tab(self):
        f = tk.Frame(self.nb, bg=T.SURFACE)
        self.nb.add(f, text="Amdahl's law")
        side = tk.Frame(f, bg=T.SURFACE, width=270)
        side.pack(side="right", fill="y", padx=(8, 4), pady=6)
        side.pack_propagate(False)
        self.amdahl_panel = ChartPanel(f, figsize=(5.5, 4))
        self.amdahl_panel.pack(side="left", fill="both", expand=True)
        ttk.Label(side, text="SERIES", style="CardCaps.TLabel").pack(anchor="w")
        self.amdahl_series = tk.StringVar()
        self.cb_series = ttk.Combobox(side, textvariable=self.amdahl_series, state="readonly")
        self.cb_series.pack(fill="x", pady=(2, 10))
        self.cb_series.bind("<<ComboboxSelected>>", lambda e: self._draw_amdahl())
        ttk.Label(side, text="ESTIMATED FROM MEASUREMENTS", style="CardCaps.TLabel").pack(
            anchor="w")
        self.lbl_fit = tk.Label(side, text="—", bg=T.SURFACE, fg=T.TEXT, justify="left",
                                anchor="w", font=(T.MONO, 9), wraplength=T.px(260))
        self.lbl_fit.pack(fill="x", pady=(2, 10))
        ttk.Label(side, text="WHAT-IF (THEORETICAL) P", style="CardCaps.TLabel").pack(anchor="w")
        self.user_p = tk.DoubleVar(value=0.95)
        row = tk.Frame(side, bg=T.SURFACE)
        row.pack(fill="x", pady=(2, 0))
        ttk.Scale(row, from_=0.0, to=1.0, variable=self.user_p,
                  command=lambda v: self._draw_amdahl()).pack(side="left", fill="x", expand=True)
        self.lbl_p = tk.Label(row, text="0.95", bg=T.SURFACE, fg=T.TEXT, width=5,
                              font=(T.MONO, 9))
        self.lbl_p.pack(side="left")
        self.lbl_theory = tk.Label(side, text="", bg=T.SURFACE, fg=T.TEXT_2, justify="left",
                                   anchor="nw", font=(T.MONO, 8), wraplength=T.px(260))
        self.lbl_theory.pack(fill="x", pady=(8, 6))
        tk.Label(side, bg=T.SURFACE, fg=T.MUTED, justify="left", anchor="nw", wraplength=T.px(260),
                 font=(T.FONT, 8),
                 text="S(N) = 1 / ((1 − P) + P/N). Dots are measured; dashed curves are "
                      "theoretical. P is a least-squares estimate that assumes Amdahl's model; "
                      "memory bandwidth, SMT/hybrid cores and per-loop overheads are not part "
                      "of the model, so a poor R² means those effects dominate. Karp–Flatt "
                      "e(N) rising with N indicates growing overhead.").pack(fill="x")

    # ------------------------------------------------------------ config
    def _sizes(self):
        sizes = [n for n, v in self.size_vars.items() if v.get()]
        if self.custom_sizes.get().strip():
            sizes += B.parse_int_list(self.custom_sizes.get(), "Custom sizes", 1, 30000)
        return sorted(set(sizes))

    def _update_estimate(self, *_):
        if not hasattr(self, "lbl_est"):
            return
        self.chk_loaded.config(state="normal" if self.state.image is not None else "disabled")
        try:
            n_img = len(self._sizes()) + (1 if self.use_loaded.get() and
                                          self.state.image is not None else 0)
            n_alg = sum(v.get() for v in self.algo_vars.values())
            n_thr = len(B.parse_int_list(self.threads.get(), "Threads", 1, eng.MAX_THREADS))
            runs = n_img * n_alg * (n_thr + 1) * (int(self.reps.get()) + int(self.warmup.get()))
            self.lbl_est.config(text=f"{n_img * n_alg * (n_thr + 1)} configurations · "
                                     f"{runs} engine runs", foreground=T.MUTED)
        except ValueError as e:
            self.lbl_est.config(text=str(e), foreground=T.WARN)

    def _config(self):
        algos = [a for a, v in self.algo_vars.items() if v.get()]
        if not algos:
            raise ValueError("Select at least one algorithm.")
        sizes = self._sizes()
        use_img = self.use_loaded.get() and self.state.image is not None
        if not sizes and not use_img:
            raise ValueError("Select at least one image size (or the loaded image).")
        threads = B.parse_int_list(self.threads.get(), "Thread counts", 1, eng.MAX_THREADS)
        try:
            reps, warm, chunk = int(self.reps.get()), int(self.warmup.get()), int(self.chunk.get())
        except ValueError:
            raise ValueError("Repetitions, warm-up runs and chunk must be whole numbers.") \
                from None
        if not 1 <= reps <= 100 or not 0 <= warm <= 10 or chunk < 0:
            raise ValueError("Repetitions 1-100, warm-up 0-10, chunk >= 0.")
        return dict(algorithms=algos, sizes=sizes,
                    image=self.state.image if use_img else None,
                    image_label=f"Loaded {self.state.image.shape[1]}x{self.state.image.shape[0]}"
                    if use_img else None,
                    threads=threads, schedule=self.schedule.get(), chunk=chunk, reps=reps,
                    warmup=warm, params={a: self.state.algo_params.get(a) for a in algos})

    # ------------------------------------------------------------ run
    def run(self):
        if self.app.runner.busy:
            return
        try:
            cfg = self._config()
        except ValueError as e:
            return error(self, "Invalid settings", str(e))
        big = [n for n in cfg["sizes"] if n >= 8000]
        if big and len(cfg["algorithms"]) > 2:
            from tkinter import messagebox
            if not messagebox.askyesno("Long benchmark", "8000×8000 images with several "
                                       "algorithms can take many minutes. Continue?", parent=self):
                return
        self.exp = None
        self.table.clear()
        self.lbl_best.config(text="Running…")
        self._redraw_all()
        self.btn_run.config(state="disabled")
        self.btn_stop.config(state="normal")
        system = self.app.system_info
        algos = ", ".join(eng.ALGO_BY_ID[a].name for a in cfg["algorithms"])

        def work(ctx):
            return B.run_thread_scaling(self.engine, cfg, ctx, system)

        self.app.runner.submit("Benchmark", work, on_done=self._done, on_error=self._failed,
                               on_event=self._event,
                               meta={"kind": "benchmark", "algorithm": algos,
                                     "schedule": cfg["schedule"],
                                     "threads": ",".join(map(str, cfg["threads"]))})

    def _event(self, kind, payload):
        if kind != "measurement":
            return
        exp, m = payload
        exp.basis = self.basis.get()
        self.exp = exp
        self.table.add(measurement_row(exp, m), ("seq",) if m.is_sequential else
                       (() if m.correct else ("bad",)))
        self.table.tree.yview_moveto(1.0)
        self._redraw_visible(mark_all=True)

    def _failed(self, err):
        self.btn_run.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.app.runner.default_error(err)

    def _done(self, exp):
        self.btn_run.config(state="normal")
        self.btn_stop.config(state="disabled")
        exp.basis = self.basis.get()
        if not exp.measurements:
            self.lbl_best.config(text="Benchmark stopped before any configuration finished.")
            self.app.set_status("Benchmark stopped.", "warn")
            return
        try:
            exp.save_json()
        except OSError as e:
            self.state.log(f"Could not save results: {e}", "error")
        self.state.scaling = exp
        n = len(exp.measurements)
        if exp.cancelled:
            self.app.set_status(f"Benchmark stopped — {n} measurements kept.", "warn")
        else:
            self.app.set_status(f"Benchmark finished: {n} measurements.", "good")
        best = max((exp.best(k) for k in exp.groups() if exp.best(k)), key=exp.speedup,
                   default=None)
        self.state.log(f"Benchmark ({n} measurements)" + (
            f": best {exp.speedup(best):.2f}× at {best.threads} threads ({best.algorithm})"
            if best else ""), "benchmark")
        self.state.emit("experiment")

    # ------------------------------------------------------------ display
    def _on_experiment(self):
        if self.state.scaling is not None and not self.app.runner.busy:
            self.show_experiment(self.state.scaling)

    def show_experiment(self, exp):
        self.exp = exp
        if exp is None:
            return
        exp.basis = self.basis.get()
        rows = []
        groups = exp.groups()
        best_ids = {id(exp.best(k)) for k in groups}
        for m in exp.measurements:
            tags = ("seq",) if m.is_sequential else (("bad",) if not m.correct else
                                                     (("best",) if id(m) in best_ids else ()))
            rows.append((measurement_row(exp, m), tags))
        self.table.set_rows(rows)
        lines = []
        for k in groups:
            b = exp.best(k)
            if b and groups[k]["seq"]:
                lines.append(f"★ Best for {k[0]} · {k[1]}: {b.threads} threads "
                             f"({b.schedule}) → {fmt_time(exp.time(b))}, "
                             f"{exp.speedup(b):.2f}×, efficiency {fmt_pct(exp.efficiency(b))}")
        head = f"{exp.title} · {exp.created}" + (" · stopped early" if exp.cancelled else "")
        self.lbl_best.config(text=head + ("\n" + "\n".join(lines[:6]) if lines else ""))
        algos = sorted({m.algorithm for m in exp.measurements})
        self.cb_filter.config(values=["All algorithms"] + algos)
        if self.filter.get() not in self.cb_filter["values"]:
            self.filter.set("All algorithms")
        keys = [f"{k[0]} · {k[1]}" for k in groups]
        self.cb_series.config(values=keys)
        if self.amdahl_series.get() not in keys and keys:
            self.amdahl_series.set(keys[-1])
        self._redraw_all()

    def _basis_changed(self):
        if self.exp:
            self.show_experiment(self.exp)

    def _algo_filter(self):
        f = self.filter.get()
        return None if f == "All algorithms" else f

    def _redraw_all(self):
        self._dirty = set(self.panels) | {"amdahl"}
        self._redraw_visible()

    def _redraw_visible(self, mark_all=False):
        if mark_all:
            self._dirty = set(self.panels) | {"amdahl"}
        key = self._tab_key()
        if key is None or key == "table" or key not in self._dirty:
            return
        self._dirty.discard(key)
        if key == "amdahl":
            if mark_all and self.exp is not None:
                keys = [f"{k[0]} · {k[1]}" for k in self.exp.groups()]
                self.cb_series.config(values=keys)
                if self.amdahl_series.get() not in keys and keys:
                    self.amdahl_series.set(keys[-1])
            self._draw_amdahl()
            return
        panel, fn = self.panels[key]
        exp, algo = self.exp, self._algo_filter()
        panel.draw(lambda fig, th: fn(fig.add_subplot(111), exp, th, algo))

    def _amdahl_data(self):
        if not self.exp:
            return None, [], [], None
        sel = self.amdahl_series.get()
        for k in self.exp.groups():
            if f"{k[0]} · {k[1]}" == sel:
                fit, pts, kf = self.exp.amdahl(k)
                return fit, pts, kf, k
        return None, [], [], None

    def _draw_amdahl(self):
        p = round(self.user_p.get(), 2)
        self.lbl_p.config(text=f"{p:.2f}")
        fit, pts, kf, key = self._amdahl_data()
        maxn = max(self.engine.max_threads, max((n for n, _ in pts), default=1))
        self.amdahl_panel.draw(lambda fig, th: charts.plot_amdahl(
            fig.add_subplot(111), th, pts, fit, p, maxn))
        if not pts or fit is None:
            self.lbl_fit.config(text="Run a benchmark to estimate P.")
            self.lbl_theory.config(text="")
            return
        lim = amdahl_limit(fit.p) if fit.valid else float("nan")
        txt = (f"P (parallel)  {fit.p:.3f}\n1-P (serial)  {1 - fit.p:.3f}\n"
               f"R²            {fit.r2:.2f}\n"
               f"limit S(∞)   {'∞' if math.isinf(lim) else f'{lim:.1f}×'}\n"
               if fit.valid else "Not enough points.\n")
        kf_txt = "  ".join(f"{n}:{e:.3f}" for n, e in kf if math.isfinite(e))
        txt += f"Karp–Flatt e(N)\n {kf_txt or '-'}"
        if fit.note:
            txt += "\n⚠ " + fit.note
        self.lbl_fit.config(text=txt)
        rows = ["N   meas.  fit*  what-if*"]
        for n, s in pts:
            f_ = amdahl_speedup(fit.p, n) if fit.valid else float("nan")
            rows.append(f"{n:<3}{s:>6.2f}{f_:>6.2f}{amdahl_speedup(p, n):>8.2f}")
        rows.append("* theoretical (Amdahl)")
        self.lbl_theory.config(text="\n".join(rows))

    # ------------------------------------------------------------ export
    def _need_data(self):
        if not self.exp or not self.exp.measurements:
            error(self, "No data", "Run a benchmark (or load a saved run) first.")
            return False
        return True

    def export_csv(self):
        if not self._need_data():
            return
        path = filedialog.asksaveasfilename(parent=self, title="Export results",
                                            defaultextension=".csv",
                                            initialfile="benchmark_results.csv",
                                            initialdir=B.RESULTS_DIR, filetypes=[("CSV", "*.csv")])
        if path:
            try:
                self.exp.to_csv(path)
            except OSError as e:
                return error(self, "Export failed", str(e))
            self.app.set_status(f"Exported {path}", "good")

    def save_current(self):
        if not self._need_data():
            return
        name = self._tab_key()
        if name == "table":
            return error(self, "No chart selected", "Select a chart tab first.")
        panel = self.amdahl_panel if name == "amdahl" else self.panels[name][0]
        path = panel.export(self, f"{name}.png")
        if path:
            self.app.set_status(f"Saved {path}", "good")

    def save_graphs(self):
        """Save all charts (light theme) into a folder, in PNG, PDF or SVG."""
        if not self._need_data():
            return
        folder = filedialog.askdirectory(parent=self, title="Folder for the graphs",
                                         initialdir=B.RESULTS_DIR)
        if not folder:
            return
        from tkinter import simpledialog
        fmt = simpledialog.askstring("Format", "File format: png, pdf or svg", initialvalue="png",
                                     parent=self)
        if not fmt:
            return
        fmt = fmt.strip().lower().lstrip(".")
        if fmt not in ("png", "pdf", "svg"):
            return error(self, "Invalid format", "Choose png, pdf or svg.")
        exp, algo = self.exp, self._algo_filter()
        saved = []
        for key, _, fn in TABS:
            path = os.path.join(folder, f"{key}.{fmt}")
            save_figure(lambda fig, th, fn=fn: fn(fig.add_subplot(111), exp, th, algo), path)
            saved.append(path)
        fit, pts, _, _ = self._amdahl_data()
        if pts:
            path = os.path.join(folder, f"amdahl.{fmt}")
            save_figure(lambda fig, th: charts.plot_amdahl(fig.add_subplot(111), th, pts, fit,
                                                           round(self.user_p.get(), 2)), path)
            saved.append(path)
        self.app.set_status(f"Saved {len(saved)} graphs to {folder}", "good")

    def load_saved(self):
        path = filedialog.askopenfilename(parent=self, title="Load saved benchmark",
                                          initialdir=B.EXPERIMENTS_DIR,
                                          filetypes=[("Experiment JSON", "thread_scaling_*.json"),
                                                     ("JSON", "*.json")])
        if not path:
            return
        try:
            exp = B.load_experiment(path)
            if exp.kind != B.KIND_SCALING:
                raise ValueError("This file is not a thread-scaling benchmark.")
        except Exception as e:
            return error(self, "Could not load", str(e))
        self.state.scaling = exp
        self.show_experiment(exp)
        self.state.emit("experiment")

    def on_show(self):
        self._update_estimate()
        self._redraw_visible()

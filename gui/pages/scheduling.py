"""Scheduling Analysis page: static vs dynamic vs guided (x chunk sizes) for the
same image, algorithm and thread count, measured round-robin for fairness."""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, ttk

import engine as eng
import theme as T
from components.widgets import Card, ChartPanel, StatTile, Table, error, labeled
from core import benchmark as B
from utils import charts
from utils.metrics import fmt_pct, fmt_time, fmt_x
from utils.report_generator import scheduling_observations

COLUMNS = [("sched", "Schedule", 90, "w"), ("chunk", "Chunk", 64, "center"),
           ("median", "Median", 80, "e"), ("mean", "Mean", 80, "e"), ("min", "Min", 80, "e"),
           ("max", "Max", 80, "e"), ("std", "Std", 70, "e"), ("speedup", "Speedup", 66, "e"),
           ("eff", "Efficiency", 72, "e"), ("delta", "vs best", 66, "e"),
           ("ok", "Output", 60, "center")]

EXPLAIN = (
    "static — rows are split into equal blocks (or round-robin chunks) before the loop "
    "starts. Lowest overhead; best when every row costs the same and every core is equally "
    "fast.\n\n"
    "dynamic — threads grab the next chunk from a shared queue when they finish one. "
    "Balances uneven work or uneven cores (e.g. hybrid P/E-core CPUs) at the cost of one "
    "synchronised dequeue per chunk; tiny chunks (1 row) maximise that overhead.\n\n"
    "guided — like dynamic, but chunks start large (remaining/threads) and shrink towards "
    "the chunk size, giving dynamic's balance with fewer dequeues.\n\n"
    "Chunk = rows per work item; 0 uses the OpenMP default (static: one block per thread, "
    "dynamic: 1, guided: 1 minimum).\n\n"
    "Fairness: every configuration uses the same image, algorithm, parameters and thread count, "
    "gets the same warm-up, and repetitions are interleaved round-robin so slow drift (thermal "
    "throttling, background load) affects all schedules equally.")


class SchedulingPage(tk.Frame):
    title = "Scheduling Analysis"
    subtitle = "Compare OpenMP static, dynamic and guided scheduling and chunk sizes, fairly."

    def __init__(self, parent, app):
        super().__init__(parent, bg=T.BG)
        self.app = app
        self.engine = app.engine
        self.state = app.state
        self.exp = None
        self._build()
        self.state.on("image", self._image_changed)

    def _build(self):
        cfg = Card(self, "Experiment configuration")
        cfg.pack(fill="x")
        g = cfg.body
        for i in range(6):
            g.grid_columnconfigure(i, weight=1)
        self.algo = tk.StringVar(value=eng.ALGO_BY_ID[eng.FILTER_CANNY].name)
        labeled(g, "Algorithm", lambda p: ttk.Combobox(
            p, textvariable=self.algo, values=[a.name for a in eng.ALGORITHMS],
            state="readonly", width=22), 0, 0)
        self.source = tk.StringVar(value="2000")
        self.cb_source = labeled(g, "Image", lambda p: ttk.Combobox(
            p, textvariable=self.source, state="readonly", width=14,
            values=["512", "1000", "2000", "4000", "8000"]), 0, 1)
        self.threads = tk.StringVar(value=str(self.engine.max_threads))
        labeled(g, "Threads", lambda p: ttk.Spinbox(p, from_=1, to=256, width=6,
                                                    textvariable=self.threads), 0, 2)
        self.chunks = tk.StringVar(value="0,1,8,64")
        labeled(g, "Chunk sizes (0 = default)", lambda p: ttk.Entry(
            p, textvariable=self.chunks, width=14), 0, 3)
        self.reps = tk.StringVar(value="5")
        labeled(g, "Repetitions", lambda p: ttk.Spinbox(p, from_=1, to=100, width=6,
                                                        textvariable=self.reps), 0, 4)
        self.warmup = tk.StringVar(value="1")
        labeled(g, "Warm-up", lambda p: ttk.Spinbox(p, from_=0, to=10, width=6,
                                                    textvariable=self.warmup), 0, 5)
        row = tk.Frame(g, bg=T.SURFACE)
        row.grid(row=1, column=0, columnspan=6, sticky="ew", pady=(4, 0))
        ttk.Label(row, text="Schedules:", style="CardMuted.TLabel").pack(side="left")
        self.sched_vars = {}
        for s in eng.SCHEDULE_NAMES:
            v = tk.BooleanVar(value=True)
            self.sched_vars[s] = v
            ttk.Checkbutton(row, text=s, variable=v, style="Card.TCheckbutton").pack(
                side="left", padx=(8, 0))
        self.btn_run = ttk.Button(row, text=f"{T.icon('play')}  Compare schedules",
                                  style="Accent.TButton", command=self.run)
        self.btn_run.pack(side="left", padx=(24, 0))
        self.btn_stop = ttk.Button(row, text="Stop", style="Danger.TButton",
                                   command=self.app.runner.cancel, state="disabled")
        self.btn_stop.pack(side="left", padx=(8, 0))
        ttk.Button(row, text="Export CSV…", command=self.export_csv).pack(side="left",
                                                                            padx=(16, 0))
        ttk.Button(row, text="Save chart…", command=self.save_chart).pack(side="left",
                                                                            padx=(8, 0))
        ttk.Button(row, text="Load saved…", command=self.load_saved).pack(side="left",
                                                                            padx=(8, 0))

        tiles = tk.Frame(self, bg=T.BG)
        tiles.pack(fill="x", pady=(12, 0))
        self.t_best = StatTile(tiles, "Best schedule", icon_name="spark", accent=T.GOOD)
        self.t_time = StatTile(tiles, "Best time", icon_name="clock")
        self.t_speed = StatTile(tiles, "Best speedup", icon_name="benchmark", accent=T.GOOD)
        self.t_spread = StatTile(tiles, "Worst vs best", icon_name="warn", accent=T.WARN)
        for i, t in enumerate((self.t_best, self.t_time, self.t_speed, self.t_spread)):
            t.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 10, 0))
            tiles.grid_columnconfigure(i, weight=1, uniform="t")

        body = tk.PanedWindow(self, orient="horizontal", bg=T.BG, sashwidth=8, bd=0)
        body.pack(fill="both", expand=True, pady=(12, 0))
        left = Card(body, "Results", padding=12)
        self.table = Table(left.body, COLUMNS, height=10)
        self.table.pack(fill="both", expand=True)
        self.lbl_obs = tk.Label(left.body, text="", bg=T.SURFACE, fg=T.TEXT_2, justify="left",
                                anchor="w", wraplength=T.px(560), font=(T.FONT, 9))
        self.lbl_obs.pack(fill="x", pady=(8, 0))
        body.add(left, minsize=T.px(420), width=T.px(620), stretch="always")
        right = Card(body, padding=8)
        self.nb = ttk.Notebook(right.body)
        self.nb.pack(fill="both", expand=True)
        self.p_time = ChartPanel(self.nb, figsize=(6.5, 4))
        self.p_speed = ChartPanel(self.nb, figsize=(6.5, 4))
        self.nb.add(self.p_time, text="Execution time")
        self.nb.add(self.p_speed, text="Speedup")
        ex = tk.Frame(self.nb, bg=T.SURFACE)
        tk.Label(ex, text=EXPLAIN, bg=T.SURFACE, fg=T.TEXT_2, justify="left", anchor="nw",
                 wraplength=T.px(520), font=(T.FONT, 10)).pack(fill="both", expand=True, padx=12,
                                                         pady=12)
        self.nb.add(ex, text="How schedules work")
        body.add(right, minsize=T.px(420), stretch="always")
        self.draw()

    def _image_changed(self):
        vals = ["512", "1000", "2000", "4000", "8000"]
        if self.state.image is not None:
            vals.append("Loaded image")
        self.cb_source.config(values=vals)
        if self.source.get() == "Loaded image" and self.state.image is None:
            self.source.set("2000")

    # ------------------------------------------------------------ run
    def run(self):
        if self.app.runner.busy:
            return
        try:
            schedules = [s for s, v in self.sched_vars.items() if v.get()]
            if not schedules:
                raise ValueError("Select at least one schedule.")
            chunks = B.parse_int_list(self.chunks.get(), "Chunk sizes", 0, 10_000_000)
            threads = int(self.threads.get())
            reps, warm = int(self.reps.get()), int(self.warmup.get())
            if not 1 <= threads <= eng.MAX_THREADS or not 1 <= reps <= 100 or not 0 <= warm <= 10:
                raise ValueError("Threads 1-1024, repetitions 1-100, warm-up 0-10.")
        except ValueError as e:
            msg = str(e) if "invalid literal" not in str(e) else "Enter whole numbers."
            return error(self, "Invalid settings", msg)
        spec = eng.ALGO_BY_NAME[self.algo.get()]
        cfg = dict(algorithm=spec.id, params=self.state.algo_params.get(spec.id), threads=threads,
                   schedules=schedules, chunks=chunks, reps=reps, warmup=warm)
        if self.source.get() == "Loaded image":
            img = self.state.image
            cfg.update(image=img, image_label=f"Loaded {img.shape[1]}x{img.shape[0]}")
        else:
            cfg["size"] = int(self.source.get())
        self.btn_run.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.table.clear()
        system = self.app.system_info
        self.app.runner.submit(
            "Scheduling comparison", lambda ctx: B.run_scheduling(self.engine, cfg, ctx, system),
            on_done=self._done, on_error=self._failed,
            meta={"kind": "scheduling", "algorithm": spec.name, "threads": threads,
                  "schedule": "/".join(schedules)})

    def _failed(self, err):
        self.btn_run.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.app.runner.default_error(err)

    def _done(self, exp):
        self.btn_run.config(state="normal")
        self.btn_stop.config(state="disabled")
        if not exp.measurements:
            self.app.set_status("Scheduling comparison stopped before any round finished.",
                                "warn")
            return
        try:
            exp.save_json()
        except OSError as e:
            self.state.log(f"Could not save results: {e}", "error")
        self.state.scheduling = exp
        self.show(exp)
        par = [m for m in exp.measurements if not m.is_sequential]
        if par:
            b = min(par, key=exp.time)
            self.state.log(f"Scheduling: best {b.schedule}/chunk {b.chunk or 'default'} "
                           f"({exp.speedup(b):.2f}×, {b.algorithm})", "benchmark")
        self.app.set_status("Scheduling comparison " + ("stopped (partial results)."
                                                        if exp.cancelled else "finished."),
                            "warn" if exp.cancelled else "good")
        self.state.emit("experiment")

    # ------------------------------------------------------------ display
    def show(self, exp):
        self.exp = exp
        par = [m for m in exp.measurements if not m.is_sequential]
        best = min(par, key=exp.time) if par else None
        worst = max(par, key=exp.time) if par else None
        rows = []
        for m in exp.measurements:
            st = m.stats
            seq = m.is_sequential
            delta = "—" if seq or not best else (
                "best" if m is best else f"+{(exp.time(m) / exp.time(best) - 1) * 100:.1f}%")
            rows.append(((("Sequential" if seq else m.schedule), "—" if seq else
                          (m.chunk or "default"), fmt_time(st.median), fmt_time(st.mean),
                          fmt_time(st.min), fmt_time(st.max), fmt_time(st.std),
                          "1.00×" if seq else fmt_x(exp.speedup(m)),
                          "—" if seq else fmt_pct(exp.efficiency(m)), delta,
                          "—" if seq else ("✓ same" if m.correct else "✗ DIFF")),
                         ("seq",) if seq else (("best",) if m is best else
                                               (("bad",) if not m.correct else ()))))
        self.table.set_rows(rows)
        if best:
            self.t_best.set(f"{best.schedule}", f"chunk {best.chunk or 'default'} · "
                                                f"{best.threads} threads", T.GOOD)
            self.t_time.set(fmt_time(exp.time(best)), f"median of {best.stats.n} runs")
            self.t_speed.set(fmt_x(exp.speedup(best)), f"efficiency {fmt_pct(exp.efficiency(best))}")
            self.t_spread.set(f"+{(exp.time(worst) / exp.time(best) - 1) * 100:.1f}%",
                              f"{worst.schedule}, chunk {worst.chunk or 'default'}")
        m0 = exp.measurements[0]
        self.lbl_obs.config(text=f"{m0.algorithm} · {m0.image} · {exp.created}\n" +
                            "\n".join("• " + o for o in scheduling_observations(exp)))
        self.draw()

    def draw(self):
        exp = self.exp
        self.p_time.draw(lambda fig, th: charts.plot_scheduling_time(fig.add_subplot(111), exp, th))
        self.p_speed.draw(lambda fig, th: charts.plot_scheduling_speedup(fig.add_subplot(111),
                                                                         exp, th))

    # ------------------------------------------------------------ export
    def export_csv(self):
        if not self.exp:
            return error(self, "No data", "Run a scheduling comparison first.")
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".csv",
                                            initialfile="scheduling_results.csv",
                                            initialdir=B.RESULTS_DIR, filetypes=[("CSV", "*.csv")])
        if path:
            try:
                self.exp.to_csv(path)
            except OSError as e:
                return error(self, "Export failed", str(e))
            self.app.set_status(f"Exported {path}", "good")

    def save_chart(self):
        if not self.exp:
            return error(self, "No data", "Run a scheduling comparison first.")
        panel = self.p_speed if self.nb.index(self.nb.select()) == 1 else self.p_time
        path = panel.export(self, "scheduling.png")
        if path:
            self.app.set_status(f"Saved {path}", "good")

    def load_saved(self):
        path = filedialog.askopenfilename(
            parent=self, initialdir=B.EXPERIMENTS_DIR,
            filetypes=[("Scheduling JSON", "scheduling_*.json"), ("JSON", "*.json")])
        if not path:
            return
        try:
            exp = B.load_experiment(path)
            if exp.kind != B.KIND_SCHEDULING:
                raise ValueError("This file is not a scheduling comparison.")
        except Exception as e:
            return error(self, "Could not load", str(e))
        self.state.scheduling = exp
        self.show(exp)
        self.state.emit("experiment")

    def on_show(self):
        if self.exp is None and self.state.scheduling is not None:
            self.show(self.state.scheduling)

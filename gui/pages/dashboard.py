"""Dashboard: overview of the engine, the machine, the latest real benchmark and
this session's activity. Nothing is shown that was not measured or recorded."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import engine as eng
import theme as T
from components.widgets import Badge, Card, ChartPanel, StatTile
from utils import charts

KIND_COLORS = {"process": T.ACCENT, "benchmark": T.GOOD, "report": T.WARN, "error": T.BAD,
               "warn": T.WARN, "info": T.MUTED}


class DashboardPage(tk.Frame):
    title = "Dashboard"
    subtitle = "Overview of the parallel engine, this machine and your latest results."

    def __init__(self, parent, app):
        super().__init__(parent, bg=T.BG)
        self.app = app
        self.engine = app.engine
        self.state = app.state
        self._build()
        for ev in ("experiment", "activity"):
            self.state.on(ev, self.refresh)

    def _build(self):
        hero = Card(self, padding=22)
        hero.pack(fill="x")
        b = hero.body
        badges = tk.Frame(b, bg=T.SURFACE)
        badges.pack(anchor="w")
        Badge(badges, "C++17").pack(side="left", padx=(0, 6))
        Badge(badges, f"OpenMP {self.engine.openmp_version}" if self.engine.has_openmp
              else "OpenMP OFF", fg=T.GOOD if self.engine.has_openmp else T.BAD,
              bg=T.GOOD_SOFT if self.engine.has_openmp else T.BAD_SOFT).pack(side="left",
                                                                            padx=(0, 6))
        Badge(badges, "Python · Tkinter · ctypes", fg=T.TEXT_2, bg=T.SURFACE_2).pack(
            side="left")
        tk.Label(b, text="Parallel Image Processing Studio", bg=T.SURFACE, fg=T.TEXT,
                 font=(T.FONT_DISPLAY, 24, "bold")).pack(anchor="w", pady=(10, 2))
        tk.Label(b, bg=T.SURFACE, fg=T.TEXT_2, font=(T.FONT, 10), justify="left", anchor="w",
                 wraplength=T.px(700),
                 text="Eight image-processing algorithms implemented in C++ with a sequential "
                      "baseline and an OpenMP row-parallel version that produce bit-identical "
                      "output. Measure speedup and efficiency, compare scheduling strategies, "
                      "analyse Amdahl's law and image quality, and export academic reports."
                 ).pack(anchor="w", fill="x")

        tiles = tk.Frame(self, bg=T.BG)
        tiles.pack(fill="x", pady=(12, 0))
        info = self.app.system_info
        self.t_algos = StatTile(tiles, "Algorithms", str(len(eng.ALGORITHMS)),
                                "in the C++/OpenMP engine", "layers")
        phys = info.get("physical_cores")
        self.t_cpu = StatTile(tiles, "CPU threads", str(info.get("logical_processors") or
                                                      self.engine.num_procs),
                              f"logical processors · {phys} physical cores" if phys
                              else "logical processors", "chip", T.GOOD)
        self.t_omp = StatTile(tiles, "OpenMP", "Enabled" if self.engine.has_openmp else
                              "Disabled", f"v{self.engine.openmp_version} · default "
                                          f"{self.engine.max_threads} threads",
                              "check" if self.engine.has_openmp else "warn",
                              T.GOOD if self.engine.has_openmp else T.BAD)
        self.t_last = StatTile(tiles, "Last benchmark", "None yet", "run one to see results",
                               "benchmark", T.WARN)
        for i, t in enumerate((self.t_algos, self.t_cpu, self.t_omp, self.t_last)):
            t.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 10, 0))
            tiles.grid_columnconfigure(i, weight=1, uniform="d")
        if not self.engine.has_openmp:
            self.t_omp.value.config(fg=T.BAD)

        row = tk.Frame(self, bg=T.BG)
        row.pack(fill="both", expand=True, pady=(12, 0))
        row.grid_columnconfigure(0, weight=2)
        row.grid_columnconfigure(1, weight=3)
        row.grid_columnconfigure(2, weight=2)
        row.grid_rowconfigure(0, weight=1)

        qa = Card(row, "Quick actions")
        qa.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        acts = [("open", "Open image", lambda: self._go_process("open")),
                ("image", "Generate test image", lambda: self._go_process("gen")),
                ("benchmark", "Thread-scaling benchmark", lambda: self.app.navigate("benchmark")),
                ("schedule", "Compare schedules", lambda: self.app.navigate("scheduling")),
                ("quality", "Image quality", lambda: self.app.navigate("quality")),
                ("report", "PDF report", lambda: self.app.navigate("reports"))]
        for ic, text, cmd in acts:
            ttk.Button(qa.body, text=f"{T.icon(ic)}   {text}", command=cmd).pack(fill="x",
                                                                                pady=(0, 6))

        perf = Card(row, "Performance overview", "Measured speedup from the latest thread-scaling "
                                                 "benchmark.")
        perf.grid(row=0, column=1, sticky="nsew", padx=(0, 10))
        self.chart = ChartPanel(perf.body, figsize=(5.5, 3.2))
        self.chart.pack(fill="both", expand=True)

        act = Card(row, "Recent activity", "This session")
        act.grid(row=0, column=2, sticky="nsew")
        self.activity = tk.Frame(act.body, bg=T.SURFACE)
        self.activity.pack(fill="both", expand=True)
        self.refresh()

    def _go_process(self, what):
        page = self.app.pages["processing"]
        self.app.navigate("processing")
        if what == "open":
            page.open_image()
        else:
            page.gen_size.set("2000")
            page.generate()

    def refresh(self):
        exp = self.state.scaling
        if exp is not None and exp.measurements:
            best = max((exp.best(k) for k in exp.groups() if exp.best(k) and
                        exp.groups()[k]["seq"]), key=exp.speedup, default=None)
            if best:
                self.t_last.set(f"{exp.speedup(best):.2f}×",
                                f"{best.algorithm} · {best.threads} threads · "
                                f"{exp.created}", T.GOOD)
            self.chart.draw(lambda fig, th: charts.plot_speedup(fig.add_subplot(111), exp, th))
        else:
            self.chart.draw(lambda fig, th: charts.empty_state(
                fig.add_subplot(111), th, "Speedup vs thread count",
                "No benchmark results yet.\nUse “Run a thread-scaling benchmark”."))
        for w in self.activity.winfo_children():
            w.destroy()
        items = list(reversed(self.state.activity))[:9]
        if not items:
            tk.Label(self.activity, text="No activity in this session yet.", bg=T.SURFACE,
                     fg=T.MUTED, font=(T.FONT, 9)).pack(anchor="w")
        for ts, text, kind in items:
            f = tk.Frame(self.activity, bg=T.SURFACE)
            f.pack(fill="x", pady=(0, 7))
            tk.Frame(f, bg=KIND_COLORS.get(kind, T.MUTED), width=3).pack(side="left", fill="y")
            tk.Label(f, text=ts, bg=T.SURFACE, fg=T.MUTED, font=(T.MONO, 8)).pack(
                side="left", padx=(8, 6), anchor="n")
            tk.Label(f, text=text, bg=T.SURFACE, fg=T.TEXT_2, font=(T.FONT, 9), justify="left",
                     anchor="w", wraplength=T.px(190)).pack(side="left", fill="x", expand=True)

    def on_show(self):
        pass


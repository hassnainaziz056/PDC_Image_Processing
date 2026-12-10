"""Performance Monitor page: live CPU / memory (psutil) and the running job.
Values come straight from the OS; when unavailable an explicit state is shown."""
from __future__ import annotations

import time
import tkinter as tk
from tkinter import ttk

import theme as T
from components.live_charts import CoreBars, LiveChart
from components.widgets import Card, StatTile
from utils.system_info import ResourceSampler

INTERVAL_MS = 1000


class MonitorPage(tk.Frame):
    title = "Performance Monitor"
    subtitle = "Live system utilisation and the state of the current processing job."

    def __init__(self, parent, app):
        super().__init__(parent, bg=T.BG)
        self.app = app
        self.engine = app.engine
        self.state = app.state
        self.sampler = ResourceSampler()
        self.visible = False
        self.last = None
        self._build()
        self.app.runner.listeners.append(self._job_changed)
        self.after(500, self._tick)

    def _build(self):
        info = self.app.system_info
        tiles = tk.Frame(self, bg=T.BG)
        tiles.pack(fill="x")
        self.t_cpu = StatTile(tiles, "CPU utilisation", icon_name="chip")
        self.t_mem = StatTile(tiles, "System memory", icon_name="memory", accent=T.WARN)
        self.t_app = StatTile(tiles, "App memory (RSS)", icon_name="memory", accent=T.GOOD)
        self.t_omp = StatTile(tiles, "OpenMP threads", icon_name="layers")
        self.t_procs = StatTile(tiles, "Logical processors", icon_name="chip", accent=T.GOOD)
        for i, t in enumerate((self.t_cpu, self.t_mem, self.t_app, self.t_omp, self.t_procs)):
            t.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 10, 0))
            tiles.grid_columnconfigure(i, weight=1, uniform="m")
        phys = info.get("physical_cores")
        self.t_procs.set(str(info.get("logical_processors") or self.engine.num_procs),
                         f"physical cores: {phys if phys else 'unavailable'}")
        if not self.sampler.available:
            for t in (self.t_cpu, self.t_mem, self.t_app):
                t.set("Unavailable", "install psutil to enable", T.MUTED)

        mid = tk.Frame(self, bg=T.BG)
        mid.pack(fill="both", expand=True, pady=(12, 0))
        mid.grid_columnconfigure(0, weight=3)
        mid.grid_columnconfigure(1, weight=2)
        mid.grid_rowconfigure(0, weight=1)
        mid.grid_rowconfigure(1, weight=1)
        c1 = Card(mid, padding=10)
        c1.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=(0, 10))
        self.cpu_chart = LiveChart(c1.body, "Total CPU utilisation", T.ACCENT)
        self.cpu_chart.pack(fill="both", expand=True)
        c2 = Card(mid, padding=10)
        c2.grid(row=1, column=0, sticky="nsew", padx=(0, 10))
        self.mem_chart = LiveChart(c2.body, "System memory in use", T.WARN)
        self.mem_chart.pack(fill="both", expand=True)
        c3 = Card(mid, padding=10)
        c3.grid(row=0, column=1, sticky="nsew", pady=(0, 10))
        self.cores = CoreBars(c3.body)
        self.cores.pack(fill="both", expand=True)
        if not self.sampler.available:
            self.cpu_chart.unavailable = self.mem_chart.unavailable = self.cores.unavailable = True

        job = Card(mid, "Current job", padding=14)
        job.grid(row=1, column=1, sticky="nsew")
        g = job.body
        self.job_labels = {}
        for i, (k, cap) in enumerate((("status", "Status"), ("name", "Job"),
                                      ("algorithm", "Algorithm"), ("schedule", "Schedule"),
                                      ("threads", "Threads"), ("elapsed", "Elapsed"))):
            ttk.Label(g, text=cap.upper(), style="CardCaps.TLabel").grid(row=i, column=0,
                                                                         sticky="w", pady=2)
            lab = tk.Label(g, text="—", bg=T.SURFACE, fg=T.TEXT, anchor="w",
                           font=(T.FONT, 10))
            lab.grid(row=i, column=1, sticky="w", padx=(12, 0), pady=2)
            self.job_labels[k] = lab
        g.grid_columnconfigure(1, weight=1)
        self.job_bar = ttk.Progressbar(g, mode="determinate", maximum=1.0)
        self.job_bar.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(10, 2))
        self.job_text = tk.Label(g, text="", bg=T.SURFACE, fg=T.MUTED, anchor="w",
                                 font=(T.FONT, 8), wraplength=T.px(360), justify="left")
        self.job_text.grid(row=7, column=0, columnspan=2, sticky="ew")

        foot = tk.Frame(self, bg=T.BG)
        foot.pack(fill="x", pady=(10, 0))
        self.pause = tk.BooleanVar(value=False)
        ttk.Checkbutton(foot, text="Pause sampling while a benchmark is running",
                        variable=self.pause).pack(side="left")
        tk.Label(foot, bg=T.BG, fg=T.MUTED, font=(T.FONT, 8),
                 text="1 sample/s via psutil (<1 ms CPU); canvas charts redraw only while "
                      "this page is visible, so monitoring barely disturbs measurements."
                 ).pack(side="left", padx=(14, 0))
        self._job_changed(None)

    # ------------------------------------------------------------ sampling
    def _tick(self):
        job = self.state.job
        paused = self.pause.get() and job and job.get("kind") in ("benchmark", "scheduling")
        if self.sampler.available and not paused:
            s = self.sampler.sample()
            if s:
                self.last = s
                self.cpu_chart.push(s["cpu_total"])
                self.mem_chart.push(s["mem_percent"])
                self.cores.set(s["cpu_per_core"])
                self.app.update_footer_cpu(s["cpu_total"])
        if self.visible:
            self._paint()
        self.after(INTERVAL_MS, self._tick)

    def _paint(self):
        s = self.last
        if s:
            self.t_cpu.set(f"{s['cpu_total']:.1f}%", f"this app: {s['proc_cpu']:.0f}% "
                                                    "(100% = one core)",
                           T.BAD if s["cpu_total"] > 90 else T.TEXT)
            self.t_mem.set(f"{s['mem_percent']:.1f}%",
                           f"{s['mem_used_gb']:.1f} of {s['mem_total_gb']:.1f} GB")
            self.t_app.set(f"{s['proc_rss_mb']:.0f} MB", f"{s['proc_threads']} OS threads")
        elif self.sampler.available:
            self.t_cpu.set("…", "collecting first sample")
        self.cpu_chart.redraw()
        self.mem_chart.redraw()
        self.cores.redraw()
        self._paint_job(self.state.job)

    def _job_changed(self, job):
        configured = self.state.configured_threads or self.engine.max_threads
        if job and job.get("threads"):
            self.t_omp.set(str(job["threads"]), "used by the running job")
        else:
            self.t_omp.set(str(configured), f"configured · OpenMP default "
                                            f"{self.engine.max_threads}")
        if self.visible:
            self._paint_job(job)

    def _paint_job(self, job):
        L = self.job_labels
        if not job:
            L["status"].config(text="Idle", fg=T.MUTED)
            for k in ("name", "algorithm", "schedule", "threads", "elapsed"):
                L[k].config(text="—")
            self.job_bar.config(value=0)
            self.job_text.config(text="No job running.")
            return
        L["status"].config(text="Cancelling" if job.get("cancelling") else "Running",
                           fg=T.WARN if job.get("cancelling") else T.GOOD)
        L["name"].config(text=job.get("name", "—"))
        L["algorithm"].config(text=str(job.get("algorithm", "—"))[:48])
        L["schedule"].config(text=str(job.get("schedule", "—")))
        thr = job.get("threads")
        L["threads"].config(text="sequential" if thr == 0 else str(thr or "—"))
        L["elapsed"].config(text=f"{time.time() - job['started']:.1f} s")
        self.job_bar.config(value=job.get("progress", 0))
        self.job_text.config(text=f"{job.get('progress', 0) * 100:.0f}% · {job.get('text', '')}")

    def on_show(self):
        self.visible = True
        self._paint()

    def on_hide(self):
        self.visible = False

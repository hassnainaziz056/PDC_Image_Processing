"""
tasks.py - Background job runner.

Long operations run in a worker thread so the GUI never freezes. The worker
never touches Tk widgets: it posts messages to a queue that the Tk main loop
drains every 50 ms (the only thread-safe way to update Tkinter).

One job runs at a time (the engine's progress counter / cancel flag are
global). The C++ calls release the GIL, so the OpenMP threads run freely.
"""
from __future__ import annotations

import queue
import threading
import time
import traceback

import engine as eng


class TaskContext:
    """Handed to the job function; safe to call from the worker thread."""

    def __init__(self, runner):
        self._runner = runner
        self._cancel = threading.Event()

    def cancelled(self):
        return self._cancel.is_set()

    def progress(self, fraction, text="", span=0.0):
        """fraction: overall 0..1. span: the share of the total the next single engine call
        represents; the runner adds span * engine.progress() for smooth live progress."""
        self._runner._q.put(("progress", float(fraction), text, float(span)))

    def emit(self, kind, payload=None):
        self._runner._q.put(("event", kind, payload))


class TaskRunner:
    def __init__(self, root, engine, state):
        self.root = root
        self.engine = engine
        self.state = state
        self._q = queue.Queue()
        self._ctx = None
        self._handlers = None
        self._base = 0.0
        self._span = 0.0
        self._text = ""
        self.listeners = []         # callbacks(job_dict | None) for status bar / monitor
        self.on_busy = None         # callback(name) when a job is refused because one runs
        self.root.after(50, self._poll)

    @property
    def busy(self):
        return self._ctx is not None

    def submit(self, name, fn, on_done=None, on_error=None, on_event=None, meta=None):
        """Run fn(ctx) in the background. Returns False if another job is running."""
        if self.busy:
            if self.on_busy:
                self.on_busy(name)
            return False
        self.engine.clear_cancel()
        self._ctx = TaskContext(self)
        self._handlers = (on_done, on_error, on_event)
        self._base, self._span, self._text = 0.0, 0.0, "Starting…"
        self.state.job = dict(meta or {}, name=name, started=time.time(), progress=0.0,
                              text=self._text, cancelling=False)
        ctx = self._ctx

        def worker():
            try:
                result = fn(ctx)
                self._q.put(("done", result))
            except BaseException as e:  # reported to the user in the main thread
                self._q.put(("error", e, traceback.format_exc()))

        threading.Thread(target=worker, name=f"job:{name}", daemon=True).start()
        self._notify()
        return True

    def cancel(self):
        if self._ctx is not None:
            self._ctx._cancel.set()
            self.engine.cancel()          # interrupts the running C++ loop
            if self.state.job:
                self.state.job["cancelling"] = True
                self.state.job["text"] = "Cancelling…"
            self._notify()

    def _notify(self):
        for cb in list(self.listeners):
            cb(self.state.job)

    def _poll(self):
        try:
            while True:
                msg = self._q.get_nowait()
                kind = msg[0]
                if kind == "progress":
                    _, self._base, self._text, self._span = msg
                elif kind == "event":
                    if self._handlers and self._handlers[2]:
                        self._handlers[2](msg[1], msg[2])
                elif kind in ("done", "error"):
                    on_done, on_error, _ = self._handlers or (None, None, None)
                    self._ctx = None
                    self._handlers = None
                    self.state.job = None
                    self._notify()
                    if kind == "done":
                        if on_done:
                            on_done(msg[1])
                    else:
                        err, tb = msg[1], msg[2]
                        if on_error:
                            on_error(err)
                        else:
                            self.default_error(err, tb)
        except queue.Empty:
            pass
        if self.state.job is not None:
            live = self._span * self.engine.progress() if self._span else 0.0
            self.state.job["progress"] = min(1.0, self._base + live)
            if not self.state.job.get("cancelling"):
                self.state.job["text"] = self._text
            self._notify()
        self.root.after(50, self._poll)

    def default_error(self, err, tb=""):
        from tkinter import messagebox
        if isinstance(err, eng.EngineCancelled):
            self.state.log("Operation cancelled.", "warn")
            return
        msg = friendly_error(err)
        self.state.log(f"Error: {msg}", "error")
        messagebox.showerror("Operation failed", msg, parent=self.root)


def friendly_error(err):
    if isinstance(err, (MemoryError, eng.EngineMemoryError)):
        return ("Not enough memory for this operation. Try a smaller image or close other "
                "applications.")
    if isinstance(err, (ValueError, eng.EngineError)):
        return str(err)
    return f"{type(err).__name__}: {err}"

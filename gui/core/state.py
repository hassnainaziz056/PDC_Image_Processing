"""
state.py - Shared application state with a tiny publish/subscribe mechanism.

Events: "image" (input changed), "result" (processing finished),
"experiment" (benchmark / scheduling data changed), "activity", "job".
Callbacks always run on the Tk main thread.
"""
from __future__ import annotations

import datetime as _dt


class AppState:
    def __init__(self):
        self.image = None            # current input (numpy, full resolution)
        self.original_image = None   # input before any noise was added
        self.image_name = ""
        self.result = None           # dict from the processing page (see processing.py)
        self.scaling = None          # latest thread-scaling Experiment
        self.scheduling = None       # latest scheduling Experiment
        self.algo_params = {}        # {algorithm id: params dict} from the processing page
        self.configured_threads = None
        self.job = None              # dict describing the running background job
        self.activity = []           # [(timestamp, text, kind)] this session only
        self._listeners = {}

    def on(self, event, callback):
        self._listeners.setdefault(event, []).append(callback)

    def emit(self, event, *args):
        for cb in list(self._listeners.get(event, [])):
            cb(*args)

    def log(self, text, kind="info"):
        self.activity.append((_dt.datetime.now().strftime("%H:%M:%S"), text, kind))
        del self.activity[:-100]
        self.emit("activity")

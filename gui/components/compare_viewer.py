"""
compare_viewer.py - Before/after image comparison with a draggable split
slider, zoom (wheel / buttons), panning and per-pixel inspection.

Only display transforms (crop + resize for the screen) happen here; the
full-resolution arrays are never modified.
"""
from __future__ import annotations

import tkinter as tk

import numpy as np
from PIL import Image, ImageTk

import theme as T

PYRAMID_MAX = 2048          # preview level used when zoomed out


class CompareViewer(tk.Frame):
    def __init__(self, parent, on_inspect=None):
        super().__init__(parent, bg=T.SURFACE)
        self.on_inspect = on_inspect
        self.canvas = tk.Canvas(self, bg="#14171d", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.a = self.b = None            # full-res numpy arrays
        self.pa = self.pb = None          # full-res PIL
        self.qa = self.qb = None          # preview PIL
        self.qscale = 1.0
        self.labels = ("Original", "Processed")
        self.mode = "slider"              # slider | a | b
        self.split = 0.5
        self.zoom = 1.0                   # screen px per image px
        self.ox = self.oy = 0.0           # image coords of the canvas top-left
        self._photo = None
        self._drag = None
        c = self.canvas
        c.bind("<Configure>", lambda e: self.render())
        c.bind("<ButtonPress-1>", self._press)
        c.bind("<B1-Motion>", self._motion_drag)
        c.bind("<ButtonRelease-1>", lambda e: setattr(self, "_drag", None))
        c.bind("<Motion>", self._hover)
        c.bind("<MouseWheel>", self._wheel)
        c.bind("<Button-4>", lambda e: self._zoom_at(1.25, e.x, e.y))
        c.bind("<Button-5>", lambda e: self._zoom_at(0.8, e.x, e.y))
        c.bind("<Double-Button-1>", lambda e: self.fit())

    # ------------------------------------------------------------ data
    def set_images(self, a, b, labels=("Original", "Processed")):
        self.a, self.b, self.labels = a, b, labels
        self.pa = Image.fromarray(a) if a is not None else None
        self.pb = Image.fromarray(b) if b is not None else None
        self.qa = self.qb = None
        if self.pa is not None:
            w, h = self.pa.size
            self.qscale = min(1.0, PYRAMID_MAX / max(w, h))
            if self.qscale < 1.0:
                size = (max(1, int(w * self.qscale)), max(1, int(h * self.qscale)))
                self.qa = self.pa.resize(size, Image.BILINEAR)
                self.qb = self.pb.resize(size, Image.BILINEAR) if self.pb is not None else None
        self.fit()

    def clear(self):
        self.set_images(None, None)

    def set_mode(self, mode):
        self.mode = mode
        self.render()

    # ------------------------------------------------------------ view
    def fit(self):
        if self.pa is None:
            self.render()
            return
        cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        w, h = self.pa.size
        self.zoom = min(cw / w, ch / h) * 0.98
        self.ox = (w - cw / self.zoom) / 2
        self.oy = (h - ch / self.zoom) / 2
        self.render()

    def actual_size(self):
        if self.pa is None:
            return
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        cx, cy = self.ox + cw / 2 / self.zoom, self.oy + ch / 2 / self.zoom
        self.zoom = 1.0
        self.ox, self.oy = cx - cw / 2, cy - ch / 2
        self.render()

    def zoom_by(self, f):
        self._zoom_at(f, self.canvas.winfo_width() / 2, self.canvas.winfo_height() / 2)

    def _zoom_at(self, f, x, y):
        if self.pa is None:
            return
        ix, iy = self.ox + x / self.zoom, self.oy + y / self.zoom
        self.zoom = float(np.clip(self.zoom * f, 0.01, 64.0))
        self.ox, self.oy = ix - x / self.zoom, iy - y / self.zoom
        self.render()

    def _wheel(self, e):
        self._zoom_at(1.25 if e.delta > 0 else 0.8, e.x, e.y)

    def _press(self, e):
        cw = self.canvas.winfo_width()
        if self.mode == "slider" and abs(e.x - self.split * cw) < 12:
            self._drag = ("split", e.x, e.y)
        else:
            self._drag = ("pan", e.x, e.y, self.ox, self.oy)

    def _motion_drag(self, e):
        if not self._drag:
            return
        if self._drag[0] == "split":
            cw = max(self.canvas.winfo_width(), 1)
            self.split = float(np.clip(e.x / cw, 0.0, 1.0))
        else:
            _, x0, y0, ox, oy = self._drag
            self.ox = ox - (e.x - x0) / self.zoom
            self.oy = oy - (e.y - y0) / self.zoom
        self.render()
        self._hover(e)

    def _hover(self, e):
        if self.a is None or not self.on_inspect:
            return
        ix, iy = int(self.ox + e.x / self.zoom), int(self.oy + e.y / self.zoom)
        h, w = self.a.shape[:2]
        if 0 <= ix < w and 0 <= iy < h:
            va = self.a[iy, ix]
            vb = self.b[iy, ix] if self.b is not None else None
            self.on_inspect(ix, iy, va, vb)
        else:
            self.on_inspect(None, None, None, None)

    # ------------------------------------------------------------ drawing
    def _crop(self, full, prev, cw, ch):
        """Render the visible region of one image into a cw x ch PIL image."""
        use_prev = prev is not None and self.zoom < self.qscale
        src, s = (prev, self.qscale) if use_prev else (full, 1.0)
        w, h = src.size
        x0, y0 = self.ox * s, self.oy * s
        x1, y1 = x0 + cw / self.zoom * s, y0 + ch / self.zoom * s
        cx0, cy0 = max(0, int(np.floor(x0))), max(0, int(np.floor(y0)))
        cx1, cy1 = min(w, int(np.ceil(x1))), min(h, int(np.ceil(y1)))
        out = Image.new("RGB", (cw, ch), "#14171d")
        if cx1 <= cx0 or cy1 <= cy0:
            return out
        region = src.crop((cx0, cy0, cx1, cy1)).convert("RGB")
        z = self.zoom / s
        dw, dh = max(1, int(round((cx1 - cx0) * z))), max(1, int(round((cy1 - cy0) * z)))
        region = region.resize((dw, dh), Image.NEAREST if z >= 2 else Image.BILINEAR)
        out.paste(region, (int(round((cx0 - x0) * z)), int(round((cy0 - y0) * z))))
        return out

    def render(self):
        c = self.canvas
        c.delete("all")
        cw, ch = max(c.winfo_width(), 10), max(c.winfo_height(), 10)
        if self.pa is None:
            c.create_text(cw // 2, ch // 2, fill=T.MUTED, font=(T.FONT, 11), justify="center",
                          text="No images to compare.\nProcess an image or load images A and B.")
            return
        if self.mode == "b" and self.pb is not None:
            frame = self._crop(self.pb, self.qb, cw, ch)
        else:
            frame = self._crop(self.pa, self.qa, cw, ch)
            if self.mode == "slider" and self.pb is not None:
                right = self._crop(self.pb, self.qb, cw, ch)
                sx = int(self.split * cw)
                if sx < cw:
                    frame.paste(right.crop((sx, 0, cw, ch)), (sx, 0))
        self._photo = ImageTk.PhotoImage(frame)
        c.create_image(0, 0, anchor="nw", image=self._photo)
        if self.mode == "slider" and self.pb is not None:
            sx = int(self.split * cw)
            c.create_line(sx, 0, sx, ch, fill="#ffffff", width=2)
            c.create_oval(sx - 11, ch / 2 - 11, sx + 11, ch / 2 + 11, fill=T.ACCENT,
                          outline="#ffffff", width=2)
            c.create_text(sx, ch / 2, text="↔", fill="#ffffff", font=(T.FONT, 10, "bold"))
            self._tag(10, 10, self.labels[0], "nw")
            self._tag(cw - 10, 10, self.labels[1], "ne")
        else:
            self._tag(10, 10, self.labels[1] if self.mode == "b" else self.labels[0], "nw")
        self._tag(cw - 10, ch - 10, f"{self.zoom * 100:.0f}%", "se")

    def _tag(self, x, y, text, anchor):
        t = self.canvas.create_text(x, y, text=text, anchor=anchor, fill="#ffffff",
                                    font=(T.FONT, 9, "bold"))
        x0, y0, x1, y1 = self.canvas.bbox(t)
        r = self.canvas.create_rectangle(x0 - 6, y0 - 3, x1 + 6, y1 + 3, fill="#000000",
                                         outline="", stipple="gray50")
        self.canvas.tag_raise(t, r)

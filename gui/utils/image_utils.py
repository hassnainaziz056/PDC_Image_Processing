"""
image_utils.py - Image file I/O (Pillow) and channel-layout conversion.

Only decoding / encoding and channel-layout conversion happen in Python;
every image-processing algorithm runs in the C++ engine.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = 400_000_000        # allow very large test images

OPEN_TYPES = [("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.ppm *.pgm *.gif"),
              ("All files", "*.*")]
SAVE_TYPES = [("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp"), ("TIFF", "*.tif"),
              ("WebP", "*.webp")]
MIN_SIDE = 1


def load_image(path, keep_mode=True):
    """
    Load an image as a C-contiguous uint8 array:
      grayscale -> HxW, RGB -> HxWx3, images with transparency -> HxWx4.
    keep_mode=False always returns RGB.
    """
    if not os.path.isfile(path):
        raise ValueError(f"File not found: {path}")
    try:
        with Image.open(path) as im:
            im.load()
            mode = im.mode
            has_alpha = mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in im.info)
            if not keep_mode:
                im = im.convert("RGB")
            elif mode in ("L", "1", "I;16", "I", "F"):
                im = im.convert("L")
            elif has_alpha:
                im = im.convert("RGBA")
            else:
                im = im.convert("RGB")
            arr = np.asarray(im)
    except (OSError, SyntaxError, ValueError) as e:
        raise ValueError(f"Could not read this file as an image:\n{path}\n\n{e}") from None
    if arr.shape[0] < MIN_SIDE or arr.shape[1] < MIN_SIDE:
        raise ValueError("Image is empty.")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def save_image(arr, path):
    img = Image.fromarray(arr)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jpg", ".jpeg") and img.mode == "RGBA":
        img = img.convert("RGB")           # JPEG has no alpha channel
    img.save(path)


def channels_of(arr):
    return 1 if arr.ndim == 2 else arr.shape[2]


def describe(arr):
    h, w = arr.shape[:2]
    c = channels_of(arr)
    layout = {1: "Grayscale", 3: "RGB", 4: "RGBA"}.get(c, f"{c} ch")
    return f"{w} × {h} px · {layout} · {w * h / 1e6:.2f} MP"


def match_layout(a, b):
    """Convert b to a's channel layout (for comparing e.g. a gray and an RGB image)."""
    ca, cb = channels_of(a), channels_of(b)
    if ca == cb:
        return b
    mode = {1: "L", 3: "RGB", 4: "RGBA"}[ca]
    return np.ascontiguousarray(np.asarray(Image.fromarray(b).convert(mode)))


def drop_paths(tk_root, data):
    """Parse a tkinterdnd2 drop payload into a list of file paths."""
    try:
        return list(tk_root.tk.splitlist(data))
    except Exception:
        return [data.strip("{}")]

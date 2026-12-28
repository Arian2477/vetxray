"""Shared test-data helpers for build_gate.py and verify_app.py."""
from __future__ import annotations

import io, os, random, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "panje"))
import app  # noqa: E402

SEED = 42
PLANTS = Path(os.environ.get("PLANT_PHOTOS", "plant_photos"))


def png_bytes(arr):
    b = io.BytesIO(); Image.fromarray(arr).save(b, "PNG"); return b.getvalue()


def jpeg_bytes(arr, q):
    b = io.BytesIO(); Image.fromarray(arr).convert("RGB").save(b, "JPEG", quality=int(q)); return b.getvalue()


def through_app(data, name="x.png"):
    """Bytes -> (512 film, colourfulness) via the app's own decode + pre-processing."""
    arr, colour = app.decode(data, name)
    return app.to_film(arr), colour


def as_upload(film, r):
    """A cached film as a user might upload it: cropped to content, maybe a margin, blur, JPEG."""
    ys, xs = np.nonzero(film)
    im = Image.fromarray(film[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if len(ys) else film)
    if r.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(r.uniform(0.3, 1.2)))
    if r.random() < 0.3:
        pad = int(r.integers(8, 40)); c = int(r.choice([0, 30, 240, 255]))
        canvas = Image.new("L", (im.width + 2 * pad, im.height + 2 * pad), c); canvas.paste(im, (pad, pad)); im = canvas
    return jpeg_bytes(np.asarray(im), r.integers(55, 95)) if r.random() < 0.7 else png_bytes(np.asarray(im))


FONT = ImageFont.load_default()
WORDS = "radiograph thorax report patient date invoice total page settings upload chart plant dog cat panje".split()
KINDS = ["document", "ui", "noise", "gradient", "shapes", "checker", "texture", "page_with_small_image"]


def synthetic(r, pool):
    """Non-radiograph images people might upload by mistake. `pool` = films allowed as small embedded pictures."""
    w, h = int(r.integers(400, 1400)), int(r.integers(400, 1400))
    kind = int(r.integers(0, len(KINDS)))
    rgb = lambda lo=0, hi=256: tuple(int(v) for v in r.integers(lo, hi, 3))
    if kind == 0:
        im = Image.new("RGB", (w, h), (250, 250, 248)); d = ImageDraw.Draw(im)
        for y in range(20, h - 20, int(r.integers(14, 30))):
            d.text((20, y), " ".join(r.choice(WORDS, int(r.integers(3, 14)))), fill=(20, 20, 20), font=FONT)
    elif kind == 1:
        im = Image.new("RGB", (w, h), rgb(200)); d = ImageDraw.Draw(im)
        for _ in range(int(r.integers(5, 25))):
            x0, y0 = int(r.integers(0, w)), int(r.integers(0, h))
            d.rectangle([x0, y0, x0 + int(r.integers(20, 300)), y0 + int(r.integers(10, 120))], fill=rgb())
            d.text((x0 + 5, y0 + 5), str(r.choice(WORDS)), fill=(0, 0, 0), font=FONT)
    elif kind == 2:
        im = Image.fromarray(r.integers(0, 256, (h, w), dtype=np.uint8)).filter(ImageFilter.GaussianBlur(r.uniform(0, 3)))
    elif kind == 3:
        g = np.linspace(0, 255, w)[None].repeat(h, 0) + r.normal(0, 8, (h, w))
        im = Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)).rotate(float(r.uniform(0, 360)))
    elif kind == 4:
        im = Image.new("L", (w, h), int(r.integers(0, 60))); d = ImageDraw.Draw(im)
        for _ in range(int(r.integers(3, 30))):
            x0, y0 = int(r.integers(0, w)), int(r.integers(0, h)); s = int(r.integers(10, 300))
            (d.ellipse if r.random() < .5 else d.rectangle)([x0, y0, x0 + s, y0 + s], fill=int(r.integers(80, 256)))
        im = im.filter(ImageFilter.GaussianBlur(r.uniform(0, 6)))
    elif kind == 5:
        t = int(r.integers(4, 80)); yy, xx = np.mgrid[:h, :w]
        im = Image.fromarray((((yy // t + xx // t) % 2) * 255).astype(np.uint8))
    elif kind == 6:
        base = r.normal(128, 50, (h // 16 + 1, w // 16 + 1))
        im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC)
    else:  # light web page with text and a SMALL picture (radiograph thumbnail or grey block): not an analysable film
        g = int(r.integers(235, 256))
        im = Image.new("RGB", (w, h), (g, g, g)); d = ImageDraw.Draw(im)
        for y in range(int(r.integers(10, 60)), h - 20, int(r.integers(18, 34))):
            d.text((int(r.integers(10, 60)), y), " ".join(r.choice(WORDS, int(r.integers(2, 10)))), fill=(40, 40, 40), font=FONT)
        for _ in range(int(r.integers(1, 5))):
            x0, y0 = int(r.integers(0, w)), int(r.integers(0, h))
            d.rounded_rectangle([x0, y0, x0 + int(r.integers(60, 260)), y0 + int(r.integers(20, 60))], 10, fill=(23, 105, 59))
        f = pool[int(r.integers(len(pool)))]
        ys, xs = np.nonzero(f)
        thumb = Image.fromarray(f[ys.min():ys.max() + 1, xs.min():xs.max() + 1]) if len(ys) else Image.fromarray(f)
        side = int(min(w, h) * r.uniform(0.15, 0.35))
        thumb.thumbnail((side, side))
        im.paste(thumb.convert("RGB"), (int(r.integers(0, max(1, w - thumb.width))), int(r.integers(0, max(1, h - thumb.height)))))
    return png_bytes(np.asarray(im)), kind


def plant_paths(n):
    names = sorted(e.name for e in os.scandir(PLANTS) if e.name.lower().endswith(".jpg"))
    random.Random(SEED).shuffle(names)
    return [PLANTS / x for x in names[:n]]


def inverted(f): return ((255 - f) * (f > 0)).astype(np.uint8)
def rotated(f, k): return np.rot90(f, k).copy()

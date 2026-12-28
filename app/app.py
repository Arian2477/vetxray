"""Panje | VetXRay chest radiograph screener (research demo, not a diagnostic device).

One file, one weights file, one page:
    app.py              this server (FastAPI)
    vetxray_chest.pt    findings model + input gate (built by scripts/build_gate.py)
    index.html          the Persian page

Run:
    pip install -r requirements.txt
    python app.py                      # http://127.0.0.1:8000

API:
    POST /api/analyze   multipart field "image" (JPEG, PNG, WebP or DICOM, max 40 MB)
    GET  /health
Only dog and cat thoracic radiographs are analysed. Anything else is rejected before any finding is reported.
Uploaded files are processed in memory and never stored.
"""
from __future__ import annotations

import base64
import io
import os
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
WEIGHTS = Path(os.environ.get("VETXRAY_WEIGHTS", HERE / "vetxray_chest.pt"))
MAX_BYTES = 40 * 1024 * 1024
MIN_SIDE, MIN_LONG_SIDE = 128, 256
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
DICOM_EXTS = {".dcm", ".dicom", ""}

FINDINGS_FA = {
    "cardiomegaly": "بزرگی قلب",
    "alveolar_pattern": "الگوی آلوئولار",
    "bronchial_pattern": "الگوی برونشیال",
    "pleural_effusion": "افیوژن پلورال (مایع در فضای جنب)",
    "mass": "توده",
    "interstitial_pattern": "الگوی اینترستیشیال",
    "pneumothorax": "پنوموتوراکس (هوا در فضای جنب)",
}

REJECT_FA = {
    "too_large": "حجم فایل بیشتر از ۴۰ مگابایت است.",
    "unreadable": "فایل خوانده نشد. لطفاً JPEG، PNG، WebP یا DICOM بارگذاری کنید.",
    "too_small": "تصویر خیلی کوچک است. لطفاً تصویر با کیفیت بالاتر (ضلع بلند حداقل ۲۵۶ پیکسل) بارگذاری کنید.",
    "colour_photo": "این تصویر رنگی است و رادیوگراف نیست. فقط عکس رادیولوژی قفسهٔ سینه پذیرفته می‌شود.",
    "blank": "تصویر تقریباً یکدست است و جزئیات کافی ندارد.",
    "not_chest": "این تصویر به‌عنوان رادیوگراف قفسهٔ سینهٔ سگ یا گربه شناخته نشد. "
                 "فقط رادیوگراف قفسهٔ سینه (نمای جانبی یا DV/VD، در جهت درست) قابل بررسی است.",
}


# ---------------------------------------------------------------- pre-processing (same as training cache)
def window_percentile(arr: np.ndarray) -> np.ndarray:
    """Clip to [P0.5, P99.5] and rescale to [0, 1]."""
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(arr[::4, ::4], [0.5, 99.5])
    if hi - lo < 1e-6:
        lo, hi = float(arr.min()), float(arr.max()) + 1e-6
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def letterbox_u8(img: np.ndarray, size: int = 512) -> np.ndarray:
    """Long side -> size (Lanczos), zero-pad to a square, uint8."""
    h, w = img.shape
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = np.asarray(Image.fromarray(img.astype(np.float32)).resize((nw, nh), Image.Resampling.LANCZOS))
    out = np.zeros((size, size), np.float32)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = np.clip(small, 0, 1)
    return np.round(out * 255).astype(np.uint8)


def trim_borders(a: np.ndarray, tol: float) -> np.ndarray:
    """Remove near-uniform outer rows/columns (screenshot or page margins)."""
    rows, cols = np.flatnonzero(a.std(1) > tol), np.flatnonzero(a.std(0) > tol)
    if len(rows) < a.shape[0] * 0.3 or len(cols) < a.shape[1] * 0.3:
        return a
    return a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def colourfulness(rgb: np.ndarray) -> float:
    """Hasler-Suesstrunk colourfulness on 0-255 RGB. Grey films ~0; a uniform tint stays low; photos are > 30."""
    r, g, b = (rgb[..., i].astype(np.float32) for i in range(3))
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def decode(data: bytes, filename: str = "") -> tuple[np.ndarray, float]:
    """Bytes -> (2-D float image where bright = dense, colourfulness). Raises ValueError if unreadable."""
    ext = Path(filename).suffix.lower()
    if ext in IMAGE_EXTS or (ext not in DICOM_EXTS and data[128:132] != b"DICM"):
        try:
            with Image.open(io.BytesIO(data)) as im:
                im = ImageOps.exif_transpose(im)
                im.thumbnail((2048, 2048))
                if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
                    bg = Image.new("RGBA", im.size, (0, 0, 0, 255))
                    im = Image.alpha_composite(bg, im.convert("RGBA"))
                if im.mode.startswith("I") or im.mode == "F":
                    arr, colour = np.asarray(im.convert("F"), np.float32), 0.0
                else:
                    rgb = np.asarray(im.convert("RGB"))
                    colour = colourfulness(rgb[::2, ::2])
                    arr = np.asarray(Image.fromarray(rgb).convert("L"), np.float32)
        except Exception as e:
            raise ValueError("unreadable") from e
        return trim_borders(arr, 3.0 * (arr.max() / 255.0 if arr.max() > 255 else 1.0)), colour
    try:
        import pydicom
        from pydicom.pixels import apply_modality_lut
        ds = pydicom.dcmread(io.BytesIO(data), force=True)
        arr = ds.pixel_array
        if arr.ndim == 3:
            arr = arr[0] if arr.shape[-1] not in (3, 4) else arr[..., :3].mean(-1)
        arr = apply_modality_lut(arr, ds).astype(np.float32)
        if str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper() == "MONOCHROME1":
            arr = arr.max() - arr
    except Exception as e:
        raise ValueError("unreadable") from e
    return arr, 0.0


def to_film(arr: np.ndarray) -> np.ndarray:
    """Float image -> 512 x 512 uint8 film, exactly like the training cache."""
    return letterbox_u8(window_percentile(arr), 512)


# ---------------------------------------------------------------- model
class ChestNet(nn.Module):
    def __init__(self, arch: str, n_labels: int):
        super().__init__()
        import timm
        self.backbone = timm.create_model(arch, pretrained=False, num_classes=0)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(self.backbone.num_features, n_labels)

    def forward(self, x):
        f = self.backbone(x)                       # (B, 768)
        return self.head(f), f


def build_gate_net(gate: dict | None = None, pretrained: bool = False) -> nn.Module:
    """Small CNN: upright chest film (1) vs anything else (0)."""
    import timm
    net = timm.create_model(gate["arch"] if gate else "resnet18.a1_in1k", pretrained=pretrained, num_classes=1)
    if gate and "state_dict" in gate:
        net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in gate["state_dict"].items()})
    return net


class Screener:
    def __init__(self, weights: Path = WEIGHTS, device: str | None = None):
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.labels, self.thr = ck["labels"], ck["thresholds"]
        self.size, self.version = ck["img_size"], ck["model_version"]
        self.metrics = ck.get("test_metrics", {})
        self.net = ChestNet(ck["arch"], len(self.labels))
        self.net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
        self.net.to(self.dev).eval()
        self.mean = torch.tensor(ck["mean"], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor(ck["std"], device=self.dev).view(1, 3, 1, 1)
        self.gate = ck.get("gate")                 # None only while the gate is being built
        self.gate_net = build_gate_net(self.gate).to(self.dev).eval() if self.gate else None
        self.lock = threading.Lock()

    def tensor(self, films_u8: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(films_u8)).to(self.dev).float().div(255).unsqueeze(1)
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        return (x.expand(-1, 3, -1, -1) - self.mean) / self.std

    @torch.no_grad()
    def run(self, films_u8: np.ndarray):
        """(B, 512, 512) uint8 -> (probs (B, 7), features (B, 768))."""
        logits, feats = self.net(self.tensor(films_u8))
        return torch.sigmoid(logits).cpu().numpy(), feats.float().cpu().numpy()

    @torch.no_grad()
    def gate_prob(self, films_u8: np.ndarray, net: nn.Module | None = None) -> np.ndarray:
        """(B, 512, 512) uint8 -> probability that each image is an upright dog/cat chest film."""
        net = net or self.gate_net
        s = self.gate["size"]
        x = torch.from_numpy(np.ascontiguousarray(films_u8)).to(self.dev).float().div(255).unsqueeze(1)
        x = F.interpolate(x, size=(s, s), mode="bilinear", antialias=True, align_corners=False)
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        return torch.sigmoid(net(x)[:, 0].float()).cpu().numpy()

    def distance(self, feats: np.ndarray) -> np.ndarray:
        """Mahalanobis distance of findings-model features to the training films (a second, independent check)."""
        g = self.gate
        d = feats - np.asarray(g["ood_mu"])
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, np.asarray(g["ood_prec"]), d), 0))

    def accept(self, p, dist) -> np.ndarray:
        return (p >= self.gate["p_threshold"]) & (dist <= self.gate["ood_threshold"])

    def grad_cam(self, film_u8: np.ndarray, k: int) -> np.ndarray:
        store = {}
        stage = self.net.backbone.stages[-1]
        h1 = stage.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
        h2 = stage.register_full_backward_hook(lambda m, gi, go: store.__setitem__("g", go[0]))
        try:
            x = self.tensor(film_u8[None]).requires_grad_(True)
            self.net.zero_grad()
            self.net(x)[0][0, k].backward()
        finally:
            h1.remove(); h2.remove()
        cam = F.relu((store["g"].mean((2, 3), keepdim=True) * store["a"]).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=film_u8.shape, mode="bilinear", align_corners=False)[0, 0]
        return (cam / cam.max().clamp(min=1e-8)).detach().cpu().numpy()

    def analyze(self, data: bytes, filename: str = "", heatmap: bool = True) -> dict:
        base = {"model_version": self.version,
                "scope": "Dog and cat thoracic radiographs only; 7 findings.",
                "disclaimer": "Research model; not a validated diagnostic device."}
        def reject(code, **extra):
            return {"status": "rejected", "reason": code, "message": REJECT_FA[code], **extra, **base}

        if len(data) > MAX_BYTES:
            return reject("too_large")
        try:
            arr, colour = decode(data, filename)
        except ValueError:
            return reject("unreadable")
        if min(arr.shape) < MIN_SIDE or max(arr.shape) < MIN_LONG_SIDE:
            return reject("too_small")
        if colour > self.gate["colour_threshold"]:
            return reject("colour_photo", colourfulness=round(colour, 1))
        lo, hi = np.percentile(arr, [1, 99])
        if hi - lo < 1e-6 * max(1.0, abs(hi)) or np.unique(np.round(window_percentile(arr[::4, ::4]) * 63)).size < 12:
            return reject("blank")

        film = to_film(arr)
        candidates = np.stack([film, (255 - film) * (film > 0)])        # as uploaded, and inverted polarity
        with self.lock:
            # The gate scores the upload in 8 orientations (as uploaded / inverted x 0/90/180/270 degrees) and keeps
            # the one that looks most like an upright chest film, so rotated or negative films are corrected.
            orient = np.stack([np.rot90(c, k) for c in candidates for k in range(4)])       # (8, 512, 512)
            pg = self.gate_prob(orient)
            best = int(np.argmax(pg))
            if pg[best] < self.gate["p_threshold"]:
                return reject("not_chest", gate_score=round(float(pg[best]), 3))
            chosen = orient[best]
            probs, feats = self.run(chosen[None])
            dist = float(self.distance(feats)[0])
            if dist > self.gate["ood_threshold"]:
                return reject("not_chest", gate_score=round(float(pg[best]), 3), distance=round(dist, 1))
            i, rot = divmod(best, 4)
            pr = probs[0]
            findings = []
            for k, l in enumerate(self.labels):
                m = self.metrics.get(l, {})
                findings.append({"key": l, "name_fa": FINDINGS_FA.get(l, l), "name_en": l.replace("_", " "),
                                 "score": round(float(pr[k]), 4), "threshold": round(float(self.thr[l]), 4),
                                 "flagged": bool(pr[k] >= self.thr[l]),
                                 "test_auc": round(float(m["AUC"]), 3) if "AUC" in m else None,
                                 "test_sensitivity": round(float(m["sensitivity"]), 3) if "sensitivity" in m else None})
            findings.sort(key=lambda f: (-f["flagged"], -f["score"] / max(f["threshold"], 1e-6)))
            out = {"status": "ok", "inverted": bool(i == 1), "rotated_degrees": int(rot * 90),
                   "gate_score": round(float(pg[best]), 3),
                   "findings": findings, "flagged": [f["key"] for f in findings if f["flagged"]], **base}
            if heatmap and out["flagged"]:
                k = self.labels.index(out["flagged"][0])
                with torch.enable_grad():
                    cam = self.grad_cam(chosen, k)
                out["heatmap_for"] = out["flagged"][0]
                out["heatmap_png"] = overlay_png(chosen, cam)
        return out


def overlay_png(film: np.ndarray, cam: np.ndarray) -> str:
    """Grey film + red-yellow heat overlay, cropped to the film, as a base64 PNG."""
    g = film.astype(np.float32) / 255
    heat = np.clip(cam, 0, 1)[..., None] * np.array([1.0, 0.55, 0.0]) * 0.65
    rgb = np.clip(g[..., None] * (1 - 0.5 * cam[..., None]) + heat, 0, 1)
    ys, xs = np.nonzero(film)
    if len(ys):
        rgb = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    buf = io.BytesIO()
    Image.fromarray((rgb * 255).astype(np.uint8)).save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- web server
from fastapi import FastAPI, File, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402


def create_app():
    app = FastAPI(title="Panje VetXRay", docs_url=None, redoc_url=None)
    screener = Screener(device=os.environ.get("VETXRAY_DEVICE"))     # "cpu" or "cuda"; default: GPU if present

    @app.get("/")
    def page():
        return FileResponse(HERE / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": screener.version, "labels": screener.labels,
                "device": str(screener.dev)}

    @app.post("/api/analyze")
    async def analyze(image: UploadFile = File(...)):
        data = await image.read(MAX_BYTES + 1)
        return JSONResponse(screener.analyze(data, image.filename or ""))

    return app


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(create_app(), host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))

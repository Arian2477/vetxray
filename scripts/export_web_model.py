"""Export the VetXRay findings model and input gate to ONNX for the in-browser demo (GitHub Pages).

    python scripts/export_web_model.py          -> web/models/{gate,findings}.onnx + web/models/meta.json

Everything after the 512 px film is inside the graphs, so the browser only has to build the film:
  gate.onnx      films (B, 1, 512, 512) in [0, 1]  -> prob (B,)                      upright chest film?
  findings.onnx  film  (1, 1, 512, 512) in [0, 1]  -> probs (1, 7), dist (1,), cam (1, 7, 12, 12)
The antialiased resize is written as two matrix products (exactly what F.interpolate(antialias=True) does),
Grad-CAM uses the closed-form gradient of the linear head through the final LayerNorm (no autograd needed),
and weights are stored as float16 with a Cast back to float32, which halves the download without fp16 maths.
The script checks every output against panje/app.py and stops if they disagree.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "panje"))
from app import Screener  # noqa: E402

OUT = ROOT / "web/models"
OUT.mkdir(parents=True, exist_ok=True)
S = Screener(device="cpu")
torch.set_grad_enabled(False)


def resize_matrix(n_in: int, n_out: int) -> torch.Tensor:
    """(n_out, n_in) matrix R so that R @ x == F.interpolate(x, antialias=True) along one axis."""
    eye = torch.eye(n_in).view(1, 1, n_in, n_in)                     # resizing only the width of I gives R^T
    rt = F.interpolate(eye, size=(n_in, n_out), mode="bilinear", antialias=True, align_corners=False)
    return rt[0, 0].T.contiguous()


class Prep(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.register_buffer("R", resize_matrix(512, size))
        self.register_buffer("mean", S.mean.cpu().view(1, 3, 1, 1))
        self.register_buffer("std", S.std.cpu().view(1, 3, 1, 1))

    def forward(self, x):                                               # (B, 1, 512, 512)
        x = self.R @ x @ self.R.T                                       # (B, 1, s, s)
        return (x.expand(-1, 3, -1, -1) - self.mean) / self.std


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.prep, self.net = Prep(S.gate["size"]), S.gate_net

    def forward(self, films):
        return torch.sigmoid(self.net(self.prep(films))[:, 0])


class Findings(nn.Module):
    def __init__(self):
        super().__init__()
        self.prep, bb = Prep(S.size), S.net.backbone
        self.stem, self.stages, self.norm_pre = bb.stem, bb.stages, bb.norm_pre
        self.ln = bb.head.norm                                          # LayerNorm2d after global pooling
        self.head = S.net.head
        self.register_buffer("mu", torch.tensor(np.asarray(S.gate["ood_mu"]), dtype=torch.float32))
        self.register_buffer("prec", torch.tensor(np.asarray(S.gate["ood_prec"]), dtype=torch.float32))

    def forward(self, film):
        a = self.norm_pre(self.stages(self.stem(self.prep(film))))      # (1, 768, 12, 12)
        p = a.mean((2, 3))                                              # (1, 768)
        mu, var = p.mean(1, keepdim=True), p.var(1, unbiased=False, keepdim=True)
        inv = torch.rsqrt(var + self.ln.eps)
        xhat = (p - mu) * inv
        f = xhat * self.ln.weight + self.ln.bias                        # features (1, 768)
        probs = torch.sigmoid(self.head(f))                             # (1, 7)
        d = f - self.mu
        dist = torch.sqrt(torch.clamp(((d @ self.prec) * d).sum(1), min=0))
        g = self.head.weight * self.ln.weight                           # (7, 768) d logit / d f, times gamma
        dp = inv * (g - g.mean(1, keepdim=True) - xhat * (g * xhat).mean(1, keepdim=True))   # d logit / d p
        cam = F.relu(torch.einsum("kc,bchw->bkhw", dp, a))              # (1, 7, 12, 12); spatial mean = same weights
        return probs, dist, cam


def fp16_weights(path: Path):
    """Store large float initializers as float16 + Cast to float32 (maths stays float32)."""
    m = onnx.load(str(path))
    g = m.graph
    new_inits, casts = [], []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 1024:
            name16 = init.name + "__fp16"
            new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name16))
            casts.append(helper.make_node("Cast", [name16], [init.name], to=onnx.TensorProto.FLOAT))
        else:
            new_inits.append(init)
    del g.initializer[:]
    g.initializer.extend(new_inits)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    onnx.checker.check_model(m)
    onnx.save(m, str(path))


def export(model, x, path, inputs, outputs, dyn):
    torch.onnx.export(model.eval(), (x,), str(path), input_names=inputs, output_names=outputs,
                      dynamic_axes=dyn, opset_version=17, dynamo=False)
    fp16_weights(path)
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB")


films = np.load(ROOT / "data/images_512.npy", mmap_mode="r")
idx = [0, 1500, 3000, 4500, 6000, 7000]
batch = np.stack([films[i] for i in idx])                              # (6, 512, 512) uint8
x = torch.from_numpy(batch).float().div(255).unsqueeze(1)

gate, find = Gate().eval(), Findings().eval()
export(gate, x[:2], OUT / "gate.onnx", ["films"], ["prob"], {"films": {0: "b"}, "prob": {0: "b"}})
export(find, x[:1], OUT / "findings.onnx", ["film"], ["probs", "dist", "cam"], None)

# ---------------------------------------------------------------- parity with the real app
sg = ort.InferenceSession(str(OUT / "gate.onnx"))
sf = ort.InferenceSession(str(OUT / "findings.onnx"))
pg_ref = S.gate_prob(batch)
pg_onnx = sg.run(None, {"films": x.numpy()})[0]
worst = {"gate prob": float(np.abs(pg_ref - pg_onnx).max())}
for i in range(len(batch)):
    pr_ref, ft = S.run(batch[i:i + 1])
    dist_ref = S.distance(ft)[0]
    pr, dist, cam = sf.run(None, {"film": x[i:i + 1].numpy()})
    worst["finding prob"] = max(worst.get("finding prob", 0), float(np.abs(pr_ref - pr).max()))
    worst["distance"] = max(worst.get("distance", 0), float(abs(dist_ref - dist[0])))
    k = int(np.argmax(pr_ref[0] / np.array([S.thr[l] for l in S.labels])))
    with torch.enable_grad():
        cam_ref = S.grad_cam(batch[i], k)                               # (512, 512), max-normalised
    c = torch.from_numpy(cam[:, k:k + 1])
    c = F.interpolate(c, size=(512, 512), mode="bilinear", align_corners=False)[0, 0].numpy()
    c = c / max(c.max(), 1e-8)
    worst["grad-cam"] = max(worst.get("grad-cam", 0), float(np.abs(cam_ref - c).max()))
print("max abs difference vs app.py:", {k: round(v, 5) for k, v in worst.items()})
assert worst["gate prob"] < 0.01 and worst["finding prob"] < 0.01 and worst["distance"] < 0.5 and worst["grad-cam"] < 0.05

meta = {"model_version": S.version, "labels": S.labels, "thresholds": {l: float(S.thr[l]) for l in S.labels},
        "gate": {k: float(S.gate[k]) for k in ("p_threshold", "ood_threshold", "colour_threshold")},
        "test_metrics": {l: {k: round(float(v), 3) for k, v in S.metrics.get(l, {}).items()
                             if isinstance(v, (int, float))} for l in S.labels}}
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
# reference films for the browser self-test: python film -> expected outputs
ref = {"gate": pg_ref[:2].round(5).tolist(), "probs": S.run(batch[:1])[0][0].round(5).tolist()}
(OUT / "selftest.json").write_text(json.dumps(ref))
print("wrote", OUT)

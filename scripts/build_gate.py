"""Build the input gate of the Panje app and verify the whole app end to end.

Input : results/notebook_run/vetxray_chest_convnext.pt   (trained by kaggle/vetxray_chest_findings.ipynb)
Output: panje/vetxray_chest.pt                           (findings model + gate: the only file the app needs)
        results/gate_report.json

Gate = three independent checks, all must pass:
  1. colour rule (radiographs are grey),
  2. a small CNN (ResNet-18, 256 px): "upright dog/cat chest film" vs anything else,
  3. Mahalanobis distance of the findings network's features to the training films.
The app also retries the inverted image, so negative-polarity films are corrected instead of rejected.

CNN negatives: plant photos (local Panje Plants pool; used only here, never redistributed), synthetic documents,
UI screenshots and web pages, noise, shapes, and chest films that are rotated or inverted.
Splits: CNN trained on train-split films and train negatives; thresholds chosen on validation films and validation
negatives; every reported check uses test-split films and held-out negatives.
"""
from __future__ import annotations

import io, json, math, os, random, sys, time, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "panje"))
import app  # noqa: E402  (the exact code the website runs)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.covariance import LedoitWolf  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

SEED = 42
DATA = ROOT / "data"
WORK = ROOT / "work"          # scratch cache (re-created on demand)
CKPT_IN = ROOT / "results" / "notebook_run" / "vetxray_chest_convnext.pt"
CKPT_OUT = ROOT / "panje" / "vetxray_chest.pt"
RAW = ROOT / "raw"
USER_SHOTS = sorted((ROOT / "results" / "test_inputs").glob("[0-9].png"))
COLOUR_THRESHOLD, GATE_SIZE, GATE_ARCH, STEPS = 15.0, 256, "resnet18.a1_in1k", 1500
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)

# ------------------------------------------------------------------ data
meta = pd.read_csv(DATA / "vetxray_metadata.csv").merge(pd.read_csv(DATA / "cache_index.csv"), on="FileName")
films = np.ascontiguousarray(np.load(DATA / "images_512.npy", mmap_mode="r")[meta["row"].to_numpy()])  # films[i] <-> meta row i
split = {s: meta.index[meta.split == s].to_numpy() for s in ["train", "val", "test"]}


from gate_data import (KINDS, as_upload, inverted, jpeg_bytes, plant_paths, png_bytes, rotated,  # noqa: E402
                       synthetic, through_app)


# ------------------------------------------------------------------ pools (plant decoding is slow on the HDD: cached)
paths = plant_paths(8000)
WORK.mkdir(exist_ok=True)
cache = WORK / "gate_plant_films.npy"
if cache.exists():
    plant = np.load(cache)
    colour_plant = np.load(WORK / "gate_plant_colour.npy")
else:
    log("decoding 8,000 plant photos through the app pipeline ...")
    out = [through_app(p.read_bytes(), p.name) for p in paths]
    plant = np.stack([f for f, _ in out]); colour_plant = np.array([c for _, c in out])
    np.save(cache, plant); np.save(WORK / "gate_plant_colour.npy", colour_plant)
plant_tr, plant_va, plant_te = plant[:6000], plant[6000:7000], plant[7000:]
log("plant films ready", plant.shape)

r = np.random.default_rng(1)
upl_tr = np.stack([through_app(as_upload(films[i], r))[0] for i in r.choice(split["train"], 2000, replace=False)])
pool_tr, pool_va, pool_te = films[split["train"]], films[split["val"]], films[split["test"]]
syn_tr = np.stack([through_app(synthetic(r, pool_tr)[0])[0] for _ in range(3000)])
r = np.random.default_rng(2)
upl_va = np.stack([through_app(as_upload(films[i], r))[0] for i in split["val"][:600]])
syn_va = [synthetic(r, pool_va) for _ in range(500)]
syn_va_films = np.stack([through_app(b)[0] for b, _ in syn_va])
log(f"pools: {len(split['train'])} + {len(upl_tr)} train films, {len(plant_tr)} plants, {len(syn_tr)} synthetic")

# ------------------------------------------------------------------ train the gate CNN
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def to_gpu(u8): return torch.from_numpy(np.ascontiguousarray(u8)).to(dev).float().div(255).unsqueeze(1)


def augment(x):
    """Small geometric + exposure changes that keep an upright film upright (+-10 deg, flip, zoom)."""
    B = x.shape[0]; rr = lambda: torch.rand(B, device=dev) * 2 - 1
    ang, sc = rr() * math.radians(10), 1 + rr() * 0.12
    flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    c, s = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([c * flip, -s, rr() * 0.06], 1), torch.stack([s * flip, c, rr() * 0.06], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), align_corners=False)
    return x.clamp(0, 1).pow(0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=dev))


def prep(x):
    x = F.interpolate(x, size=(GATE_SIZE, GATE_SIZE), mode="bilinear", antialias=True, align_corners=False)
    return (x.expand(-1, 3, -1, -1) - MEAN) / STD


gate_net = app.build_gate_net(pretrained=True).to(dev)
opt = torch.optim.AdamW(gate_net.parameters(), lr=3e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=STEPS, pct_start=0.1)
scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
rs = np.random.default_rng(3)
pos_pool = np.concatenate([pool_tr, upl_tr])
log("training gate CNN on", dev)
for step in range(1, STEPS + 1):
    gate_net.train()
    pos = augment(to_gpu(pos_pool[rs.integers(len(pos_pool), size=32)]))
    base = augment(to_gpu(pool_tr[rs.integers(len(pool_tr), size=15)]))
    rot = torch.cat([torch.rot90(base[i:i + 1], int(rs.integers(1, 4)), dims=(2, 3)) for i in range(10)])
    inv = (1 - base[10:]) * (base[10:] > 0)
    other = augment(to_gpu(np.concatenate([plant_tr[rs.integers(len(plant_tr), size=10)],
                                           syn_tr[rs.integers(len(syn_tr), size=7)]])))
    x = prep(torch.cat([pos, rot, inv, other]))
    y = torch.cat([torch.ones(32, device=dev), torch.zeros(32, device=dev)])
    with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        loss = F.binary_cross_entropy_with_logits(gate_net(x)[:, 0].float(), y)
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    if step % 300 == 0:
        log(f"step {step} loss {loss.item():.4f}")
gate_net.eval()

# ------------------------------------------------------------------ distance model + thresholds (validation only)
ck = torch.load(CKPT_IN, map_location="cpu", weights_only=False)
screener = app.Screener(CKPT_IN)
screener.gate = {"size": GATE_SIZE, "arch": GATE_ARCH}
screener.gate_net = gate_net


def feats_of(arr, bs=32):
    return np.concatenate([screener.run(arr[b:b + bs])[1] for b in range(0, len(arr), bs)])


def gate_p(arr, bs=64):
    return np.concatenate([screener.gate_prob(arr[b:b + bs]) for b in range(0, len(arr), bs)])


lw = LedoitWolf().fit(feats_of(pool_tr))
screener.gate.update(ood_mu=lw.location_.astype(np.float32), ood_prec=lw.precision_.astype(np.float32))
val_pos = np.concatenate([pool_va, upl_va])
p_vpos, d_vpos = gate_p(val_pos), screener.distance(feats_of(val_pos))
p_threshold = float(np.clip(np.quantile(p_vpos, 0.01), 0.05, 0.9))
ood_threshold = float(np.quantile(d_vpos, 0.995) * 1.05)
screener.gate.update(p_threshold=p_threshold, ood_threshold=ood_threshold, colour_threshold=COLOUR_THRESHOLD)
val_neg = {"plants": plant_va, "synthetic": syn_va_films,
           "rotated": np.stack([rotated(f, k) for f, k in zip(pool_va[:600], np.tile([1, 2, 3], 200))]),
           "inverted": np.stack([inverted(f) for f in pool_va[:300]])}
val_report = {"upright films accepted": float(screener.accept(p_vpos, d_vpos).mean())}
for k, v in val_neg.items():
    val_report[f"{k} accepted"] = float(screener.accept(gate_p(v), screener.distance(feats_of(v))).mean())
log(f"thresholds: gate p >= {p_threshold:.3f}, distance <= {ood_threshold:.1f} | validation: {val_report}")

gate = {"arch": GATE_ARCH, "size": GATE_SIZE, "version": "gate-2",
        "state_dict": {k: (v.half() if v.is_floating_point() else v) for k, v in gate_net.state_dict().items()},
        **{k: screener.gate[k] for k in ["ood_mu", "ood_prec", "p_threshold", "ood_threshold", "colour_threshold"]}}
ck["gate"] = gate
ck["model_version"] = "vetxray-chest-7-v1+gate2"
torch.save(ck, CKPT_OUT)
log(f"saved {CKPT_OUT} ({CKPT_OUT.stat().st_size / 1e6:.0f} MB)")

# ------------------------------------------------------------------ checks: reload exactly like the website does
screener = app.Screener(CKPT_OUT)


def accept_like_app(arr):
    """Film-level decision of the app: as uploaded, else inverted. Returns (accepted, via_inversion)."""
    acc = lambda a: screener.accept(gate_p(a), screener.distance(feats_of(a)))
    a = acc(arr); b = acc(np.stack([inverted(f) for f in arr]))
    return a | b, ~a & b


r = np.random.default_rng(4)
fast = {}
acc, inv = accept_like_app(pool_te)
fast["test chest films"] = dict(n=len(pool_te), accepted=float(acc.mean()), via_inversion=int(inv.sum()))
upl_te = np.stack([through_app(as_upload(f, r))[0] for f in pool_te])
acc, inv = accept_like_app(upl_te)
fast["test chest films as JPEG/PNG uploads"] = dict(n=len(upl_te), accepted=float(acc.mean()), via_inversion=int(inv.sum()))
acc, inv = accept_like_app(np.stack([inverted(f) for f in pool_te[:500]]))
fast["test films, inverted polarity (app inverts back)"] = dict(n=500, accepted=float(acc.mean()), via_inversion=int(inv.sum()))
for k in (1, 2, 3):
    acc, _ = accept_like_app(np.stack([rotated(f, k) for f in pool_te[:400]]))
    fast[f"test films rotated {90 * k} deg (should be rejected)"] = dict(n=400, rejected=float(1 - acc.mean()))
for sp in ["Dog", "Cat"]:
    for pr in ["LL", "DV", "VD"]:
        m = (meta.loc[split["test"], "species"].values == sp) & (meta.loc[split["test"], "projection"].values == pr)
        if m.sum():
            fast[f"test {sp} {pr} accepted"] = dict(n=int(m.sum()), accepted=float(accept_like_app(pool_te[m])[0].mean()))
acc, _ = accept_like_app(plant_te)
fast["held-out plant photos, grey (CNN gate alone)"] = dict(n=len(plant_te), accepted=float(acc.mean()))
fast["held-out plant photos, full app (colour rule first)"] = dict(
    n=len(plant_te), accepted=float((acc & (colour_plant[7000:] <= COLOUR_THRESHOLD)).mean()))
syn_te = [synthetic(r, pool_te) for _ in range(800)]
acc, _ = accept_like_app(np.stack([through_app(b)[0] for b, _ in syn_te]))
kinds = np.array([k for _, k in syn_te])
fast["held-out synthetic non-radiographs (grey path)"] = dict(
    n=len(syn_te), accepted=float(acc.mean()), by_kind={KINDS[k]: round(float(acc[kinds == k].mean()), 3) for k in range(len(KINDS))})
log("fast checks done")

# End to end: bytes in, JSON out, through Screener.analyze
e2e = {}
labels = screener.labels
test_ids = split["test"]
Y = np.array([[float(l in str(t).split("|")) for l in labels] for t in meta.loc[test_ids, "tags"]])
outs = [screener.analyze(png_bytes(films[i]), "film.png", heatmap=False) for i in test_ids]
ok = np.array([o["status"] == "ok" for o in outs])
S = np.array([[next(f["score"] for f in o["findings"] if f["key"] == l) for l in labels] if o["status"] == "ok"
              else [np.nan] * len(labels) for o in outs])
e2e["test films via PNG upload"] = dict(
    n=len(outs), accepted=float(ok.mean()),
    rejected_reasons=pd.Series([o.get("reason") for o in outs if o["status"] != "ok"]).value_counts().to_dict(),
    AP_app={l: round(float(average_precision_score(Y[ok, k], S[ok, k])), 4) for k, l in enumerate(labels)},
    AUC_app={l: round(float(roc_auc_score(Y[ok, k], S[ok, k])), 4) for k, l in enumerate(labels)},
    AP_notebook={l: round(float(ck["test_metrics"][l]["AP"]), 4) for l in labels})


def from_zips(names):
    items = []
    for zp in sorted(RAW.glob("RX_*.zip")):
        with zipfile.ZipFile(zp) as z:
            items += [(z.read(m), Path(m).name) for m in z.namelist() if "__MACOSX" not in m and Path(m).name in names]
    return items


outs = [screener.analyze(b, n, heatmap=False) for b, n in from_zips(set(meta.loc[test_ids, "FileName"].sample(80, random_state=SEED)))]
e2e["test films as original DICOM files"] = dict(n=len(outs), accepted=float(np.mean([o["status"] == "ok" for o in outs])))
xl = pd.read_excel(RAW / "File list with tags.xlsx")
excl = xl[(xl.Quality.astype(str).str.lower() == "exclude") & ~xl.FileName.isin(meta.FileName)].FileName.sample(80, random_state=SEED)
outs = [screener.analyze(b, n, heatmap=False) for b, n in from_zips(set(excl))]
e2e["curator-excluded DICOMs (whole body / thorax+abdomen / poor) - informative"] = dict(
    n=len(outs), accepted=float(np.mean([o["status"] == "ok" for o in outs])))
outs = [screener.analyze(p.read_bytes(), p.name, heatmap=False) for p in paths[7000:7500]]
e2e["plant photo files"] = dict(n=len(outs), accepted=float(np.mean([o["status"] == "ok" for o in outs])),
                                reasons=pd.Series([o.get("reason", "ok") for o in outs]).value_counts().to_dict())
outs = [screener.analyze(synthetic(r, pool_te)[0], "s.png", heatmap=False) for _ in range(400)]
e2e["synthetic files"] = dict(n=len(outs), accepted=float(np.mean([o["status"] == "ok" for o in outs])),
                              reasons=pd.Series([o.get("reason", "ok") for o in outs]).value_counts().to_dict())
shots = []
for p in USER_SHOTS:
    shots.append((p.read_bytes(), p.name))
    if p.name == "3.png":
        im = Image.open(p).convert("RGB").crop((943, 96, 1301, 446))
        shots += [(png_bytes(np.asarray(im)), "puppy.png"), (png_bytes(np.asarray(im.convert("L"))), "puppy_grey.png")]
    shots.append((png_bytes(np.asarray(Image.open(p).convert("L"))), p.stem + "_grey.png"))
e2e["user screenshots and puppy photo"] = {n: screener.analyze(b, n, heatmap=False).get("reason", "ok") for b, n in shots}
one = png_bytes(films[test_ids[int(np.argmax(Y[:, labels.index("pleural_effusion")]))]])
t = time.time(); res = screener.analyze(one, "a.png"); dt = time.time() - t
e2e["one request with heat map"] = dict(seconds=round(dt, 2), status=res["status"], flagged=res.get("flagged"),
                                        heatmap=bool(res.get("heatmap_png")), device=str(screener.dev))
e2e["guards"] = {"empty": screener.analyze(b"", "x.png")["reason"],
                 "text file": screener.analyze(b"hello world" * 100, "x.txt")["reason"],
                 "tiny": screener.analyze(png_bytes(films[test_ids[0]][::8, ::8]), "x.png")["reason"],
                 "blank": screener.analyze(png_bytes(np.full((600, 600), 128, np.uint8)), "x.png")["reason"],
                 "41 MB": screener.analyze(b"0" * (41 * 1024 * 1024), "x.png")["reason"]}

report = {"gate": {"p_threshold": p_threshold, "ood_threshold": ood_threshold, "colour_threshold": COLOUR_THRESHOLD,
                   "validation": val_report}, "fast_checks": fast, "end_to_end": e2e}
(ROOT / "results" / "gate_report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
print(json.dumps(report, indent=2, default=float))
log("done")

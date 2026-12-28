"""Verify the Panje app exactly as the website runs it: bytes in -> Screener.analyze -> JSON out.

Everything here uses TEST-split animals and held-out negatives that played no part in training or thresholds.
Writes results/app_checks.json.  Run:  python scripts/verify_app.py
"""
from __future__ import annotations

import json, sys, time, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gate_data import ROOT, KINDS, app, as_upload, inverted, jpeg_bytes, plant_paths, png_bytes, rotated, synthetic  # noqa: E402

DATA, RAW = ROOT / "data", ROOT / "raw"
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
meta = pd.read_csv(DATA / "vetxray_metadata.csv").merge(pd.read_csv(DATA / "cache_index.csv"), on="FileName")
films = np.load(DATA / "images_512.npy", mmap_mode="r")
test = meta[meta.split == "test"].reset_index(drop=True)
F = np.ascontiguousarray(films[test["row"].to_numpy()])
s = app.Screener()
log("model", s.version, "on", s.dev)
r = np.random.default_rng(7)


def run(items):
    return [s.analyze(b, n, heatmap=False) for b, n in items]


def summary(outs, n_name="n", undo=None):
    """undo = rotation (degrees) the app should apply to restore the film's original orientation."""
    st = pd.Series([o.get("reason", "ok") for o in outs])
    res = {n_name: len(outs), "accepted": round(float((st == "ok").mean()), 4), "outcomes": st.value_counts().to_dict()}
    okd = [o for o in outs if o["status"] == "ok"]
    if okd:
        res["corrections_applied"] = pd.Series([f"rot{o['rotated_degrees']}" + ("+inv" if o["inverted"] else "") for o in okd]).value_counts().to_dict()
        if undo is not None:
            res["original_orientation_restored"] = round(float(np.mean([o["rotated_degrees"] == undo for o in okd])), 4)
    return res


checks = {}
# 1. real chest films of test animals, uploaded in different ways
outs = run([(png_bytes(f), "film.png") for f in F])
checks["test chest films, PNG"] = summary(outs, undo=0)
ok = np.array([o["status"] == "ok" for o in outs])
labels = s.labels
Y = np.array([[float(l in t.split("|")) for l in labels] for t in test.tags])
S = np.array([[next(x["score"] for x in o["findings"] if x["key"] == l) for l in labels] if o["status"] == "ok"
              else [np.nan] * len(labels) for o in outs])
findings = {}
for k, l in enumerate(labels):
    pred = S[ok, k] >= s.thr[l]; y = Y[ok, k] == 1
    findings[l] = dict(positives=int(y.sum()), AP=round(float(average_precision_score(y, S[ok, k])), 3),
                       AUC=round(float(roc_auc_score(y, S[ok, k])), 3),
                       sensitivity=round(float((pred & y).sum() / y.sum()), 3),
                       specificity=round(float((~pred & ~y).sum() / (~y).sum()), 3),
                       PPV=round(float((pred & y).sum() / max(1, pred.sum())), 3))
checks["findings on accepted test films (app path)"] = findings
for sp in ["Dog", "Cat"]:
    for pr in ["LL", "DV", "VD"]:
        m = ((test.species == sp) & (test.projection == pr)).to_numpy()
        checks.setdefault("acceptance by species and view", {})[f"{sp} {pr}"] = f"{ok[m].mean():.3f} (n={m.sum()})"
log("films done")
checks["test chest films, JPEG/PNG exports (cropped, margins, blur, JPEG q55-95)"] = summary(run([(as_upload(f, r), "x.jpg") for f in F[:600]]))
checks["test films, inverted polarity"] = summary(run([(png_bytes(inverted(f)), "x.png") for f in F[:300]]), undo=0)
for k in (1, 2, 3):
    outs_r = run([(png_bytes(rotated(f, k)), "x.png") for f in F[:300]])
    res = summary(outs_r, undo=(4 - k) % 4 * 90)
    okr = np.array([o["status"] == "ok" for o in outs_r]); yr = Y[:300][okr]
    sr = np.array([[next(x["score"] for x in o["findings"] if x["key"] == l) for l in labels] for o in outs_r if o["status"] == "ok"])
    res["macro_AUC_on_accepted"] = round(float(np.mean([roc_auc_score(yr[:, j], sr[:, j]) for j in range(len(labels)) if 0 < yr[:, j].sum() < len(yr)])), 3)
    checks[f"test films rotated {90 * k} deg (want: corrected)"] = res
ok300 = ok[:300]
checks["reference: macro AUC of the same 300 films unrotated"] = round(float(np.mean(
    [roc_auc_score(Y[:300][ok300, j], S[:300][ok300, j]) for j in range(len(labels)) if 0 < Y[:300][ok300, j].sum() < ok300.sum()])), 3)
names = set(test.FileName.sample(100, random_state=1))
dcm = []
for zp in sorted(RAW.glob("RX_*.zip")):
    with zipfile.ZipFile(zp) as z:
        dcm += [(z.read(m), Path(m).name) for m in z.namelist() if "__MACOSX" not in m and Path(m).name in names]
checks["test films, original DICOM files"] = summary(run(dcm), undo=0)
log("variants done")

# 2. things that must be rejected
paths = plant_paths(8000)[7000:]          # held out from gate training and threshold choice
checks["plant photos (colour JPEG files)"] = summary(run([(p.read_bytes(), p.name) for p in paths]))
checks["plant photos converted to grey"] = summary(
    run([(jpeg_bytes(np.asarray(Image.open(p).convert("L")), 90), "g.jpg") for p in paths[:500]]))
syn = [synthetic(r, F) for _ in range(800)]
outs = run([(b, "s.png") for b, _ in syn])
kinds = np.array([k for _, k in syn]); acc = np.array([o["status"] == "ok" for o in outs])
checks["synthetic non-radiographs"] = {**summary(outs), "accepted_by_kind": {KINDS[k]: float(acc[kinds == k].mean()) for k in range(len(KINDS))}}
shots = []
for p in sorted((ROOT / "results" / "test_inputs").glob("[0-9].png")):
    shots += [(p.read_bytes(), p.name), (png_bytes(np.asarray(Image.open(p).convert("L"))), p.stem + "_grey.png")]
    if p.name == "3.png":
        im = Image.open(p).convert("RGB").crop((943, 96, 1301, 446))
        shots += [(png_bytes(np.asarray(im)), "puppy.png"), (png_bytes(np.asarray(im.convert("L"))), "puppy_grey.png")]
checks["Panje screenshots and a puppy photo"] = {n: o.get("reason", "ok") for (b, n), o in zip(shots, run(shots))}
checks["guards"] = {"empty file": s.analyze(b"", "x.png")["reason"],
                    "text file": s.analyze(b"hello world" * 100, "x.txt")["reason"],
                    "tiny image": s.analyze(png_bytes(F[0][::8, ::8]), "x.png")["reason"],
                    "blank grey image": s.analyze(png_bytes(np.full((600, 600), 128, np.uint8)), "x.png")["reason"],
                    "41 MB upload": s.analyze(b"0" * (41 * 1024 * 1024), "x.png")["reason"]}
# 3. informative: films the dataset curators excluded (whole body, thorax + abdomen, poor quality)
xl = pd.read_excel(RAW / "File list with tags.xlsx")
ex = set(xl[(xl.Quality.astype(str).str.lower() == "exclude") & ~xl.FileName.isin(meta.FileName)].FileName.sample(100, random_state=1))
exc = []
for zp in sorted(RAW.glob("RX_*.zip")):
    with zipfile.ZipFile(zp) as z:
        exc += [(z.read(m), Path(m).name) for m in z.namelist() if "__MACOSX" not in m and Path(m).name in ex]
checks["informative: curator-excluded DICOMs (mostly whole-body or thorax+abdomen films)"] = summary(run(exc))
# 4. speed and determinism
i = int(np.argmax(Y[:, labels.index("pleural_effusion")] * (S[:, labels.index("pleural_effusion")] > 0)))
b = png_bytes(F[i]); s.analyze(b, "w.png")
t = time.time(); a1 = s.analyze(b, "a.png"); dt = time.time() - t
a2 = s.analyze(b, "a.png")
checks["one request incl. heat map"] = dict(seconds=round(dt, 2), device=str(s.dev), flagged=a1.get("flagged"),
                                            label=test.tags[i], heatmap=bool(a1.get("heatmap_png")),
                                            same_answer_twice=[x["score"] for x in a1["findings"]] == [x["score"] for x in a2["findings"]])

out = ROOT / "results" / "app_checks.json"
out.write_text(json.dumps(checks, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
print(json.dumps(checks, indent=2, ensure_ascii=False, default=float))
log("saved", out)

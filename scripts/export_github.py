"""Assemble a clean, English, publishable copy of the project in ./github (ready for `git init`).

    python scripts/export_github.py

What goes in: code, notebooks (with outputs), metrics (CSV/JSON), the web app, README, a GitHub Pages site (docs/).
What never goes in: raw DICOMs and the curator spreadsheet (patient names), the image cache, model weights
(attach them to a GitHub Release instead), test screenshots, the plant photos, local paths.
"""
import html
import json
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "github"
KAGGLE_DATASET = "https://www.kaggle.com/datasets/aliranjbar333/vetxray-512-dog-and-cat-thoracic-x-rays"
ZENODO = "https://doi.org/10.5281/zenodo.19051776"
REPO_URL = "https://github.com/Arian2477/vetxray"   # e.g. "https://github.com/<your-username>/vetxray" once the repository exists

# ---------------------------------------------------------------- copy
if DST.exists():                                   # keep the git history, replace everything else
    for c in DST.iterdir():
        if c.name != ".git":
            shutil.rmtree(c) if c.is_dir() else c.unlink()
copies = {
    "kaggle/vetxray_chest_findings.ipynb": "notebooks/vetxray_chest_findings.ipynb",
    "kaggle/vetxray_model_comparison.ipynb": "notebooks/vetxray_model_comparison.ipynb",
    "kaggle/dataset-metadata.json": "kaggle/dataset-metadata.json",
    "kaggle/kernel-metadata.json": "kaggle/kernel-metadata.json",
    "kaggle/upload/kaggle_data_card.md": "kaggle/kaggle_data_card.md",
    "data/DATASET_DESCRIPTION.md": "data/DATASET_DESCRIPTION.md",
    "scripts/build_notebook.py": "scripts/build_notebook.py",
    "scripts/build_compare_notebook.py": "scripts/build_compare_notebook.py",
    "scripts/run_notebook.py": "scripts/run_notebook.py",
    "scripts/build_gate.py": "scripts/build_gate.py",
    "scripts/gate_data.py": "scripts/gate_data.py",
    "scripts/verify_app.py": "scripts/verify_app.py",
    "scripts/export_github.py": "scripts/export_github.py",
    "scripts/export_web_model.py": "scripts/export_web_model.py",
    "panje/app.py": "app/app.py",
    "panje/index.html": "app/index.html",
    "panje/requirements.txt": "app/requirements.txt",
    "requirements.txt": "requirements.txt",
    "results/app_checks.json": "results/app_checks.json",
    "results/gate_training_report.json": "results/gate_training_report.json",
}
for pattern in ["results/notebook_run/*.csv", "results/notebook_run/*.json",
                "results/model_comparison/*.csv", "results/model_comparison/*.json"]:
    for p in ROOT.glob(pattern):
        copies[str(p.relative_to(ROOT)).replace("\\", "/")] = str(p.relative_to(ROOT)).replace("\\", "/")
for src, dst in copies.items():
    s = ROOT / src
    if s.exists():
        (DST / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, DST / dst)
    else:
        print("missing (skipped):", src)

# no local paths in the published code
gd = DST / "scripts/gate_data.py"
gd.write_text(gd.read_text(encoding="utf-8").replace(r'r"G:\Panje\Plants\data"', '"plant_photos"'), encoding="utf-8")
for p in DST.glob("notebooks/*.ipynb"):        # saved outputs of local runs print absolute folders
    t = p.read_text(encoding="utf-8")
    p.write_text(re.sub(r"[A-Z]:(\\\\)+VetXRay(\\\\)+", "", t), encoding="utf-8")
for p in DST.rglob("*"):
    if p.suffix in {".py", ".md", ".json", ".html", ".txt", ".ipynb"} and p.name != "export_github.py":
        t = p.read_text(encoding="utf-8", errors="ignore")
        assert not re.search(r"[A-Z]:\\\\?(Users|Panje|VetXRay)|lotus", t), f"local path left in {p}"

# ---------------------------------------------------------------- numbers
card = json.loads((ROOT / "results/notebook_run/model_card.json").read_text())
tm = pd.read_csv(ROOT / "results/notebook_run/test_metrics.csv").set_index("finding")
checks = json.loads((ROOT / "results/app_checks.json").read_text())
cmp_path = ROOT / "results/model_comparison/comparison_table.csv"
cmp = pd.read_csv(cmp_path).set_index("model") if cmp_path.exists() else None

def pretty(f): return f.replace("_", " ")

finding_rows = [(pretty(f), int(r.positives), f"{r.AP:.2f}", f"{r.AP_lo:.2f}–{r.AP_hi:.2f}", f"{r.AUC:.2f}",
                 f"{r.sensitivity:.2f}", f"{r.specificity:.2f}") for f, r in tm.sort_values("AP", ascending=False).iterrows()]
macro_ap, macro_auc = tm.AP.mean(), tm.AUC.mean()
pair_path = ROOT / "results/model_comparison/paired_vs_convnext_tiny.csv"
pair = pd.read_csv(pair_path).set_index("model") if pair_path.exists() else None

def vs_tiny(m):
    if pair is None or m not in pair.index: return "–"
    r = pair.loc[m]
    if r.verdict == "baseline": return "reference"
    return f"{r.diff_vs_convnext_tiny:+.3f} ({r.diff_lo:+.3f} to {r.diff_hi:+.3f}): {r.verdict}"

cmp_rows = [] if cmp is None else [
    (m, r.group, f"{r.params_M:.0f} M", f"{r.val_macro_AP:.3f}", f"{r.test_macro_AP:.3f}",
     f"{r.AP_lo:.3f}–{r.AP_hi:.3f}", vs_tiny(m), f"{r.test_macro_AUC:.3f}", f"{r.ms_per_film:.1f}")
    for m, r in cmp.sort_values("test_macro_AP", ascending=False).iterrows()]

SIZE_TEXT = ("**Does a bigger network help?** Not clearly. Inside the ConvNeXt family, going from Nano (15 M) to Base "
             "(88 M, ×5.9 parameters) moved test macro AP from 0.527 to 0.561, but the paired 95 % interval of that gain "
             "(−0.009 to +0.068) includes zero, and the curve is not monotonic: Small (50 M) scored below Tiny (28 M). "
             "For Small and Base the validation score peaked at epoch 4 and then fell while the training loss kept "
             "dropping (over-fitting): with about 5,000 training films, extra capacity buys little. **Architecture mattered more than size:** ResNet-50 and "
             "ViT-Small were clearly worse than ConvNeXt-Tiny, while Swin-Tiny, ConvNeXt-Base and DenseNet-121 (7 M) were "
             "statistically indistinguishable from it. The app keeps ConvNeXt-Tiny: statistically tied with the best, at "
             "half the latency of Base.")

def md_table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])

def html_table(head, rows):
    th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tbl"><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'

F_HEAD = ["finding", "test positives", "AP", "AP 95% CI", "ROC-AUC", "sensitivity", "specificity"]
C_HEAD = ["model", "group", "params", "val macro AP", "test macro AP", "95% CI", "vs ConvNeXt-Tiny (paired 95% CI)",
          "test macro AUC", "ms / film"]
png = checks["test chest films, PNG"]["accepted"]

# ---------------------------------------------------------------- README
comparison_md = ("\n## Model comparison\n\nNine ImageNet-pretrained backbones were trained with one identical recipe "
                 "(`notebooks/vetxray_model_comparison.ipynb`). The winner is chosen on **validation**; test is reported once. "
                 "CIs are from a paired, animal-level bootstrap (1,000 resamples).\n\n" + md_table(C_HEAD, cmp_rows)
                 + "\n\n" + SIZE_TEXT + "\n") if cmp_rows else \
                ("\n## Model comparison\n\n`notebooks/vetxray_model_comparison.ipynb` trains nine backbones (ResNet-50, DenseNet-121, "
                 "EfficientNet-B3, ConvNeXt Nano/Tiny/Small/Base, Swin-Tiny, ViT-Small) with one identical recipe. Results will be added here.\n")

readme = f"""# VetXRay: AI reading of dog and cat chest X-rays

A multi-label deep-learning model that scores **7 thoracic findings** on canine and feline radiographs, with a strict
input gate that rejects anything that is not a chest film, a fair comparison of 9 network architectures and sizes,
and a small web app.

> **Research and teaching project. Not a medical device.** Do not use it to diagnose, treat or triage animals.

**Live demo:** the project page (`docs/`, GitHub Pages) lets you upload a chest film and runs the model **in your
browser** (ONNX Runtime Web; the image is never uploaded).
**Data:** [Kaggle dataset]({KAGGLE_DATASET}) · **Original data:** [Zenodo]({ZENODO})

## Results (ConvNeXt-Tiny, held-out test animals)

Test set: 1,156 films from 375 animals never seen in training. Thresholds were fixed on validation.
Macro AP **{macro_ap:.3f}**, macro ROC-AUC **{macro_auc:.3f}**.

{md_table(F_HEAD, finding_rows)}

AP (area under the precision-recall curve) is the main metric because most findings are rare: a random model scores
the prevalence, not 0.5. Findings with fewer than 100 positive training films were not modelled.
{comparison_md}
## Input gate

Through the real upload path of the app: {png:.1%} of test chest films accepted; rotated (90/180/270°) and negative films
are detected and corrected; 0 of 1,500 plant photos, 0 of 800 synthetic non-radiographs and none of the website
screenshots were accepted. Details: `results/app_checks.json`.

## Method in one paragraph

DICOM → robust percentile window → bone bright → 512 px cache. Animal-level train/val/test split (70/15/15 %, label-stratified,
no animal in two parts). Pre-trained backbone + dropout + linear head (7 sigmoid outputs), binary cross-entropy, AdamW with a
10× smaller learning rate for the backbone, 1 warm-up epoch, cosine decay, mixed precision, GPU augmentation (rotation, zoom,
shift, mirror, gamma, contrast), early stopping on validation macro AP. Evaluation: AP and ROC-AUC with animal-level bootstrap
95 % CIs, sensitivity/specificity at validation thresholds, subgroups (species, view, scanner), Grad-CAM, failure cases.

## Repository layout

```
notebooks/  vetxray_chest_findings.ipynb     main model, step by step, with figures
            vetxray_model_comparison.ipynb   9 backbones, one recipe; does size help?
scripts/    build_*.py write the notebooks · run_notebook.py runs them · build_gate.py trains the input gate
            verify_app.py end-to-end checks · export_web_model.py writes the ONNX models (checked against app.py)
            export_github.py builds this folder
app/        app.py (FastAPI) + index.html (Persian UI of panje.app)
results/    metrics (CSV/JSON) of every run
kaggle/     Kaggle dataset card and metadata
docs/       project page + in-browser demo (index.html, demo.js, models/*.onnx)
```

## Run it

```bash
pip install -r requirements.txt
# data: download the Kaggle dataset into ./data (images_512.npy, vetxray_metadata.csv, cache_index.csv)
python scripts/run_notebook.py              # main notebook (about 15 min on an RTX 4060)
python scripts/run_notebook.py compare      # model comparison (several hours on one GPU)
python scripts/run_notebook.py quick compare   # 2-minute smoke test
```

Browser demo locally: `python -m http.server -d docs 8000`, then open http://127.0.0.1:8000.

Python web app: put the weights file `vetxray_chest.pt` (see Releases) next to `app/app.py`, then `python app/app.py` and open http://127.0.0.1:8000.

## Limitations

- One university hospital, two scanners, one reader per film, retrospective labels; film-level (not study-level) scoring.
- Mass and interstitial pattern are weak. Rare findings are not covered: a missing flag never means "normal".
- The models overfit the ~5,300 training films; early stopping keeps the best validation epoch.
- A fresh external test set from another clinic is the honest next step.

## Credits and licence

Data: Banzato T., Burti S., Zotti A., Wodzinski M., canine and feline thoracic radiographs (VetXRay), CC BY 4.0,
[doi:10.5281/zenodo.19051776]({ZENODO}). This project uses a pre-processed derivative; the original authors do not endorse it.
Code: MIT licence (see `LICENSE`).
"""
(DST / "README.md").write_text(readme, encoding="utf-8")

# ---------------------------------------------------------------- docs/index.html (GitHub Pages)
cmp_html = (f"""<section><h2>Model comparison</h2>
<p>Nine pretrained networks, one identical training recipe. The winner is chosen on validation; test is reported once.
Intervals: paired, animal-level bootstrap.</p>{html_table(C_HEAD, cmp_rows)}<p>{re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(SIZE_TEXT))}</p></section>""" if cmp_rows else
            """<section><h2>Model comparison</h2><p>Nine networks (ResNet-50, DenseNet-121, EfficientNet-B3, ConvNeXt Nano/Tiny/Small/Base,
Swin-Tiny, ViT-Small) trained with one identical recipe. Results coming soon.</p></section>""")
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VetXRay: AI reading of dog and cat chest X-rays</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700;800&display=swap">
<style>
  :root{{--bg:#f7f8f6;--card:#fff;--ink:#1d2421;--muted:#5d6863;--line:#e3e7e4;--green:#17693b;--soft:#e9f3ed}}
  *{{box-sizing:border-box}}
  body{{margin:0;background:var(--bg);color:var(--ink);font-family:Vazirmatn,system-ui,sans-serif;line-height:1.7}}
  main{{max-width:960px;margin:0 auto;padding:28px 18px 60px}}
  header{{display:flex;align-items:center;gap:12px;margin-bottom:26px}}
  .logo{{width:44px;height:44px;border-radius:50%;background:var(--green);color:#fff;display:grid;place-items:center;font-weight:800}}
  header b{{font-size:20px}} header small{{display:block;color:var(--muted)}}
  h1{{font-size:clamp(28px,5vw,44px);line-height:1.25;margin:0 0 12px;font-weight:800}}
  .lead{{color:var(--muted);font-size:18px;margin:0 0 20px}}
  .links a{{display:inline-block;margin:0 8px 8px 0;padding:9px 18px;border-radius:12px;background:var(--green);color:#fff;
           text-decoration:none;font-weight:700}}
  .links a.alt{{background:var(--card);color:var(--green);border:1px solid var(--line)}}
  .note{{background:#fff7e6;border:1px solid #f3d9a4;border-radius:14px;padding:12px 16px;margin:22px 0}}
  .stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:22px 0}}
  .stat{{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:14px 16px}}
  .stat b{{display:block;font-size:26px;color:var(--green)}} .stat span{{color:var(--muted);font-size:14px}}
  section{{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:20px 22px;margin:18px 0}}
  h2{{margin:0 0 8px;font-size:22px}}
  .tbl{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:14px}}
  th,td{{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}
  th{{background:var(--soft);font-weight:700}}
  ol li{{margin-bottom:4px}} footer{{color:var(--muted);font-size:14px;margin-top:28px}}
  code{{background:var(--soft);padding:1px 6px;border-radius:6px;font-size:90%}}
  /* demo */
  #try{{border:2px solid var(--green)}}
  .vx-drop{{display:block;border:2px dashed #9fc5ad;border-radius:16px;padding:28px 16px;text-align:center;cursor:pointer;
           background:var(--soft);transition:.15s}}
  .vx-drop.over,.vx-drop:hover{{background:#dcefe3;border-color:var(--green)}}
  .vx-drop b{{display:block;font-size:18px;color:var(--green)}} .vx-drop span{{color:var(--muted);font-size:14px}}
  .vx-drop input{{display:none}}
  #vx-status{{min-height:1.6em;margin:10px 0 0;color:var(--muted)}}
  .vx-grid{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.1fr);gap:20px;margin-top:14px}}
  @media(max-width:720px){{.vx-grid{{grid-template-columns:1fr}}}}
  .vx-grid figure{{margin:0}} .vx-grid canvas{{width:100%;height:auto;border-radius:12px;background:#000;display:block}}
  figcaption{{font-size:13px;color:var(--muted);margin-top:6px}}
  .vx-summary{{margin:0 0 8px}} .vx-note{{background:#eef4fb;border-radius:10px;padding:6px 10px;font-size:14px}}
  .vx-row{{display:grid;grid-template-columns:150px 1fr 54px 76px;align-items:center;gap:10px;width:100%;padding:7px 10px;
          margin:3px 0;border:1px solid var(--line);border-radius:10px;background:#fff;font:inherit;cursor:pointer;text-align:left}}
  .vx-row.on{{border-color:#e0a63a;background:#fff8ea}} .vx-row.on .vx-name{{font-weight:700}}
  .vx-row.sel{{outline:2px solid var(--green)}}
  .vx-bar{{position:relative;height:9px;border-radius:9px;background:#edf0ee;overflow:hidden}}
  .vx-bar i{{position:absolute;inset:0 auto 0 0;background:#8fb7a0;border-radius:9px}}
  .vx-row.on .vx-bar i{{background:#e0a63a}}
  .vx-bar em{{position:absolute;left:50%;top:-2px;bottom:-2px;width:2px;background:#1d2421}}
  .vx-score{{text-align:right;font-variant-numeric:tabular-nums}}
  .vx-tag{{font-size:12px;border-radius:8px;padding:1px 7px;text-align:center;color:var(--muted)}}
  .vx-tag.strong{{background:#e0a63a;color:#fff}} .vx-tag.borderline{{background:#fbe6bd;color:#7a5410}}
  .vx-tag.below{{background:#edf0ee}}
  .vx-flags{{margin:4px 0 6px;padding-left:20px}} .vx-flags li{{margin:3px 0}}
  .vx-ppv{{font-size:13px;color:var(--muted)}} .vx-warn{{color:#a4461f}}
  .vx-small{{font-size:13px;color:var(--muted)}}
  .vx-reject{{background:#fdeeee;border:1px solid #f1c4c4;border-radius:12px;padding:12px 16px;margin-top:12px}}
</style>
<script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.min.js"></script>
<script src="demo.js"></script>
</head>
<body>
<main>
  <header><div class="logo">VX</div><div><b>VetXRay</b><small>veterinary imaging AI · research project</small></div></header>
  <h1>AI reading of dog and cat chest X-rays</h1>
  <p class="lead">A deep-learning model that scores 7 common thoracic findings on canine and feline radiographs, tested honestly
  on animals it never saw, with a gate that refuses anything that is not a chest film.</p>
  <div class="links">
    {f'<a href="{REPO_URL}">Code on GitHub</a>' if REPO_URL else ""}
    <a class="alt" href="{KAGGLE_DATASET}">Dataset on Kaggle</a>
    <a class="alt" href="{ZENODO}">Original data (Zenodo)</a>
  </div>
  <div class="note"><b>Not a medical device.</b> Research and teaching only. Do not use it to diagnose, treat or triage animals.</div>

  <section id="try"><h2>Try it on your own film</h2>
  <p>Upload a dog or cat chest radiograph (JPEG, PNG or WebP). Everything runs <b>in your browser</b>: the image is never
  uploaded to any server. Other images (photos, documents, other body parts) are refused.</p>
  <label class="vx-drop" id="vx-drop"><input type="file" id="vx-file" accept="image/png,image/jpeg,image/webp,image/bmp">
    <b>Choose a radiograph</b><span>or drop it here</span></label>
  <p id="vx-status"></p>
  <div id="vx-result" hidden></div>
  </section>

  <div class="stats">
    <div class="stat"><b>7,648</b><span>radiographs · 2,505 dogs and cats</span></div>
    <div class="stat"><b>{macro_auc:.2f}</b><span>macro ROC-AUC on test animals</span></div>
    <div class="stat"><b>{macro_ap:.2f}</b><span>macro AP (precision-recall)</span></div>
    <div class="stat"><b>0 / 2,300</b><span>non-X-ray images accepted by the gate</span></div>
  </div>

  <section><h2>Results per finding</h2>
  <p>ConvNeXt-Tiny, 1,156 test films from 375 animals. Thresholds fixed on validation. AP is the main metric because most findings
  are rare.</p>{html_table(F_HEAD, finding_rows)}</section>

  {cmp_html}

  <section><h2>How it works</h2>
  <ol>
    <li><b>Data:</b> DICOM → robust percentile window → bone bright → 512 px. Split by <b>animal</b> (70/15/15 %), so no dog or cat
        is in both training and test.</li>
    <li><b>Model:</b> ImageNet-pretrained backbone + one linear layer with 7 sigmoid outputs (a film can show several findings).</li>
    <li><b>Training:</b> AdamW, smaller learning rate for the backbone, warm-up + cosine decay, mixed precision,
        realistic augmentation (positioning and exposure), early stopping on validation.</li>
    <li><b>Evaluation:</b> AP and ROC-AUC with animal-level bootstrap intervals, subgroups (species, view, scanner),
        Grad-CAM heat maps and the worst failures shown openly.</li>
    <li><b>Input gate:</b> colour check + a small CNN + a distance test reject photos, documents and screenshots; rotated or
        negative films are corrected automatically.</li>
  </ol></section>

  <section><h2>Limitations</h2>
  <p>One university hospital, two scanners, one reader per film. Mass and interstitial pattern are weak; rare findings are not
  covered, so a missing flag never means “normal”. An external test set from another clinic is the next step.</p></section>

  <footer>Data: Banzato T., Burti S., Zotti A., Wodzinski M., VetXRay, CC BY 4.0, doi:10.5281/zenodo.19051776 (pre-processed
  derivative; the original authors do not endorse this project). Code: MIT licence.</footer>
</main>
</body>
</html>
"""
(DST / "docs").mkdir(parents=True, exist_ok=True)
shutil.copy2(ROOT / "web/demo.js", DST / "docs/demo.js")
shutil.copytree(ROOT / "web/models", DST / "docs/models", ignore=shutil.ignore_patterns("selftest.json"))
(DST / "docs/index.html").write_text(page, encoding="utf-8")

# ---------------------------------------------------------------- licence, ignore
(DST / "LICENSE").write_text("""MIT License

Copyright (c) 2026 Ali Ranjbar

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

The radiograph data are not part of this repository and are licensed separately (CC BY 4.0, doi:10.5281/zenodo.19051776).
""", encoding="utf-8")
(DST / ".gitignore").write_text("""# data and weights are never committed
data/*.npy
data/*.csv
raw/
*.pt
*.pth
*.zip
*.xlsx
results/test_inputs/
results/*quick*
__pycache__/
.ipynb_checkpoints/
.venv/
""", encoding="utf-8")

files = sorted(p for p in DST.rglob("*") if p.is_file() and ".git" not in p.parts)
print(f"wrote {DST} : {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB")
for p in files:
    print("  ", p.relative_to(DST))

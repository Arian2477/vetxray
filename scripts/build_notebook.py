"""Writes kaggle/vetxray_chest_findings.ipynb from the cells below. Then: python scripts/run_notebook.py"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# VetXRay: finding 7 thoracic abnormalities on dog and cat radiographs

**A transparent, end-to-end deep-learning baseline for veterinary chest X-rays.**

A radiologist reads a canine or feline thoracic radiograph for a handful of patterns again and again:
an enlarged heart, fluid in the pleural space, air where it should not be, lung patterns, masses.
This notebook trains one convolutional network (ConvNeXt-Tiny) to give a score for each of
**7 findings** on a single film, and evaluates it honestly on animals the model never saw.

| | |
|---|---|
| **Data** | VetXRay (Banzato, Burti, Zotti, Wodzinski), CC BY 4.0, [doi:10.5281/zenodo.19051776](https://doi.org/10.5281/zenodo.19051776). This notebook uses a 512 px pre-processed derivative with an animal-level split. |
| **Task** | Multi-label classification: one film -> 7 independent scores |
| **Model** | ConvNeXt-Tiny (ImageNet-22k pre-trained, `timm`), 384 x 384 input |
| **Evaluation** | Held-out test animals, read once; AP (PR-AUC) and ROC-AUC with 95 % animal-level bootstrap intervals; sensitivity / specificity at a threshold fixed on validation |
| **Explainability** | Grad-CAM heat maps and honest failure cases |

> **Not a medical device.** This is a research and teaching model. It must not be used to diagnose, treat or triage animals.

**Contents.** 1 Setup -> 2 Data -> 3 Which findings to keep -> 4 Split check -> 5 Augmentation -> 6 Model and training ->
7 Thresholds (validation) -> 8 Test results -> 9 Subgroups -> 10 Grad-CAM -> 11 Failure cases -> 12 Export -> 13 Limitations
""")

md("## 1. Setup")
code(r"""
import os, glob, json, math, time, random, copy, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve

SEED = 42
def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
seed_everything()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
QUICK = os.environ.get("VETXRAY_QUICK") == "1"   # smoke test only: a few batches, never a benchmark

# Find the data on Kaggle (any attached dataset that contains vetxray_metadata.csv) or locally (../data).
candidates = [os.environ.get("VETXRAY_DATA", ""), "../data", "data"]
hits = [Path(p) for p in candidates if p and (Path(p) / "vetxray_metadata.csv").exists()]
hits += [Path(p).parent for p in glob.glob("/kaggle/input/**/vetxray_metadata.csv", recursive=True)]
assert hits, "Attach the VetXRay 512 dataset (images_512.npy + vetxray_metadata.csv + cache_index.csv)."
DATA = hits[0]
# images_512.npy may sit next to the CSVs or in a sub-folder (Kaggle unpacks the uploaded zip there).
NPY = next(iter(sorted(DATA.glob("images_512.npy")) + sorted(DATA.glob("**/images_512.npy"))
                + [Path(p) for p in glob.glob("/kaggle/input/**/images_512.npy", recursive=True)]), None)
assert NPY is not None, "images_512.npy not found next to vetxray_metadata.csv"
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("../results/notebook_run")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 10})
BLUE, ORANGE, GREY, GREEN, RED = "#2a6f97", "#e07a1f", "#9aa5ad", "#2f8f5b", "#c0392b"

print(f"torch {torch.__version__} | timm {timm.__version__} | device {DEVICE}"
      + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
print("data:", DATA, "| output:", OUT, "| quick mode:", QUICK)
""")

md(r"""
## 2. The data

Each row of `vetxray_metadata.csv` is one film. `tags` holds the radiologists' findings
(`|`-separated, from the official 17-finding vocabulary, or `no_finding`). `group` is an anonymous animal id
and `split` is a ready-made **animal-level** train / validation / test split (about 70 / 15 / 15 %).
The images are stored as one `uint8` array of shape (N, 512, 512): DICOM -> robust percentile window
(P0.5-P99.5) -> bone bright -> long side 512 px -> zero padding to a square.
""")
code(r"""
meta = pd.read_csv(DATA / "vetxray_metadata.csv")
index = pd.read_csv(DATA / "cache_index.csv")
meta = meta.merge(index, on="FileName", how="inner", validate="one_to_one")
meta["tag_list"] = meta["tags"].str.split("|")

images = np.load(NPY, mmap_mode="r")
print(f"films: {len(meta):,} | animals: {meta.group.nunique():,} | image array: {images.shape} {images.dtype}")
# Put the images in the same order as the table, once, in RAM (2 GB): afterwards images[i] belongs to meta row i.
# (The array is stored in cache order; cache_index.csv says which array row holds which file.)
images = np.ascontiguousarray(images[meta["row"].to_numpy()])
meta["row"] = np.arange(len(meta))
meta.head(3)
""")
code(r"""
fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
for ax, col, title in zip(axes, ["species", "projection", "scanner", "quality"],
                          ["Species", "Projection", "Scanner", "Image quality (curated)"]):
    vc = meta[col].value_counts()
    ax.bar(vc.index.astype(str), vc.values, color=BLUE)
    for i, v in enumerate(vc.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
    ax.set_title(title); ax.tick_params(axis="x", rotation=20)
fig.suptitle("Who is in the dataset? (all films)", y=1.04, fontweight="bold")
plt.show()
""")
code(r"""
def show_grid(rows, ncols=6, size=2.3, title=None):
    rows = list(rows)
    nrows = math.ceil(len(rows) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size * 1.08))
    for ax in np.ravel(axes): ax.axis("off")
    for ax, (_, r) in zip(np.ravel(axes), rows):
        ax.imshow(images[r["row"]], cmap="gray")
        ax.set_title(f"{r['species']} {r['projection']}\n{r['tags'].replace('|', ', ')[:34]}", fontsize=7)
    if title: fig.suptitle(title, fontweight="bold")
    plt.tight_layout(); plt.show()

show_grid(meta.sample(12, random_state=1).iterrows(), title="Random films with their labels")
""")

md(r"""
## 3. Which findings can we learn reliably?

A deep network needs enough positive examples per finding to learn it and, just as important,
enough positives in the **test** set to measure it. Clinically this is the prevalence problem:
with 5 positive animals, a single extra miss changes sensitivity by 20 points, so any number would be noise.

**Rule, fixed before training:** keep a finding only if it has at least **100 positive training films**.
Rarer findings (pleural mineralization, megaesophagus, foreign body, hernias, fractures, tracheal collapse...)
are not deleted from the data. Their films stay in the dataset and simply count as negative for the 7 kept findings.
""")
code(r"""
MIN_TRAIN_POSITIVES = 100
all_tags = sorted({t for ts in meta.tag_list for t in ts} - {"no_finding"})
counts = pd.DataFrame({s: {t: int(meta[meta.split == s].tag_list.apply(lambda ts: t in ts).sum()) for t in all_tags}
                       for s in ["train", "val", "test"]})
counts["animals"] = [meta[meta.tag_list.apply(lambda ts: t in ts)].group.nunique() for t in counts.index]
counts = counts.sort_values("train", ascending=False)
LABELS = counts.index[counts.train >= MIN_TRAIN_POSITIVES].tolist()
counts["kept"] = counts.index.isin(LABELS)

fig, ax = plt.subplots(figsize=(9, 5.2))
ax.barh(counts.index[::-1], counts.train[::-1], color=[GREEN if k else GREY for k in counts.kept[::-1]])
ax.axvline(MIN_TRAIN_POSITIVES, color=RED, ls="--", lw=1)
ax.text(MIN_TRAIN_POSITIVES * 1.08, 0.3, f"cut-off = {MIN_TRAIN_POSITIVES}", color=RED, fontsize=9)
ax.set_xscale("log"); ax.set_xlabel("positive training films (log scale)")
ax.set_title(f"{len(LABELS)} of {len(counts)} findings have enough data (green)")
plt.tight_layout(); plt.show()
print("Kept findings:", LABELS)
counts
""")
code(r"""
Y = np.array([[float(l in ts) for l in LABELS] for ts in meta.tag_list], dtype=np.float32)
split_idx = {s: np.flatnonzero(meta.split.values == s) for s in ["train", "val", "test"]}
prev = pd.DataFrame({s: Y[i].mean(0) * 100 for s, i in split_idx.items()}, index=LABELS)
prev.loc["(none of the 7)"] = [100 * (Y[i].sum(1) == 0).mean() for i in split_idx.values()]
print("Prevalence (% of films) per split - similar across splits thanks to stratification:")
prev.round(1)
""")

md(r"""
## 4. Split check: no animal in two places

If the same dog appears in training and in test, the network can recognise *the dog* (its ribs, its collar, its
implants) instead of the disease, and the test score is inflated. This is **data leakage**, the machine-learning
version of grading a student on the exact cases they studied. The split was made per animal (`group`);
here we verify it.
""")
code(r"""
groups = {s: set(meta.loc[i, "group"]) for s, i in split_idx.items()}
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    overlap = groups[a] & groups[b]
    assert not overlap, f"{len(overlap)} animals in both {a} and {b}"
    print(f"{a:>5} vs {b:<5}: 0 shared animals")
print({s: f"{len(i):,} films / {len(groups[s]):,} animals" for s, i in split_idx.items()})
""")

md(r"""
## 5. Pre-processing and augmentation (on the GPU)

Augmentation imitates what changes between real films without changing the diagnosis: small rotations and shifts
(positioning), zoom (collimation), left-right mirror, gamma and contrast (exposure, scanner).
It is applied **only to training batches**. Validation and test films are only resized to 384 px.
""")
code(r"""
IMG = 384
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

def to_input(u8, train=False):
    # u8: (B, 512, 512) uint8 tensor on DEVICE  ->  (B, 3, IMG, IMG) normalised float
    x = u8.float().div(255).unsqueeze(1)                                   # (B, 1, 512, 512)
    if train:
        B, dev = x.shape[0], x.device
        r = lambda: torch.rand(B, device=dev) * 2 - 1                     # uniform in [-1, 1]
        ang, scale = r() * math.radians(7), 1 + r() * 0.08
        flip = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
        cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
        theta = torch.stack([torch.stack([cos * flip, -sin, r() * 0.05], 1),
                             torch.stack([sin * flip, cos, r() * 0.05], 1)], 1)   # (B, 2, 3)
        x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), align_corners=False)
        x = x.clamp(0, 1).pow(0.85 + 0.3 * torch.rand(B, 1, 1, 1, device=dev))         # exposure
        x = ((x - 0.5) * (0.9 + 0.2 * torch.rand(B, 1, 1, 1, device=dev)) + 0.5
             + 0.05 * (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1)).clamp(0, 1)        # contrast, brightness
    x = F.interpolate(x, size=(IMG, IMG), mode="bilinear", antialias=True, align_corners=False)
    return (x.expand(-1, 3, -1, -1) - MEAN) / STD                         # grey -> 3 channels

demo = torch.from_numpy(np.repeat(images[split_idx["train"][:1]], 6, 0)).to(DEVICE)
seed_everything(3)
aug = to_input(demo, train=True)
aug = (aug * STD + MEAN)[:, 0].clamp(0, 1).cpu().numpy()
fig, axes = plt.subplots(1, 6, figsize=(15, 2.8))
for k, ax in enumerate(axes):
    ax.imshow(images[split_idx["train"][0]] if k == 0 else aug[k], cmap="gray"); ax.axis("off")
    ax.set_title("original" if k == 0 else f"augmented #{k}", fontsize=9)
plt.tight_layout(); plt.show()
""")

md(r"""
## 6. Model and training

* **Backbone:** ConvNeXt-Tiny pre-trained on ImageNet-22k (`timm`). Natural-image features (edges, textures, shapes)
  transfer surprisingly well to radiographs; training from scratch on ~5 k films does clearly worse.
* **Head:** dropout + one linear layer with 7 outputs. Each output goes through its own sigmoid,
  because a film can show several findings at once (multi-label, not multi-class).
* **Loss:** binary cross-entropy. **Optimiser:** AdamW, a 10x smaller learning rate for the pre-trained backbone
  than for the new head, 1 warm-up epoch then cosine decay, mixed precision.
* **Model selection:** the epoch with the best **validation macro AP**. AP (area under the precision-recall curve)
  is the right summary for rare findings: unlike accuracy it is not inflated by the many negative films.
""")
code(r"""
class ChestNet(nn.Module):
    def __init__(self, n_labels, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=pretrained, num_classes=0)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(self.backbone.num_features, n_labels)    # 768 -> 7

    def features(self, x):                                              # (B, 3, 384, 384) -> (B, 768)
        return self.backbone(x)

    def forward(self, x):                                               # -> (B, 7) logits
        return self.head(self.drop(self.features(x)))

EPOCHS, PATIENCE, BATCH = (2, 1, 16) if QUICK else (20, 5, 16)
LR_HEAD, LR_BACKBONE, WD = 1e-3, 1e-4, 0.05
MAX_BATCHES = 20 if QUICK else None

seed_everything()
model = ChestNet(len(LABELS)).to(DEVICE)
opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": LR_BACKBONE},
                         {"params": model.head.parameters(), "lr": LR_HEAD}], weight_decay=WD)
steps_per_epoch = MAX_BATCHES or math.ceil(len(split_idx["train"]) / BATCH)
total = EPOCHS * steps_per_epoch
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / steps_per_epoch if s < steps_per_epoch
                                          else 0.5 * (1 + math.cos(math.pi * (s - steps_per_epoch) / max(1, total - steps_per_epoch))))
scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M | steps/epoch: {steps_per_epoch}")
""")
code(r"""
Y_t = torch.from_numpy(Y)

@torch.no_grad()
def predict(idx, net=None, batch=32):
    net = net or model
    net.eval(); out = []
    for b in range(0, len(idx), batch):
        x = to_input(torch.from_numpy(images[idx[b:b + batch]]).to(DEVICE))
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            out.append(torch.sigmoid(net(x).float()).cpu())
    return torch.cat(out).numpy()

def macro_ap(y, p):
    return float(np.mean([average_precision_score(y[:, k], p[:, k]) for k in range(y.shape[1])]))

history, best, best_state, bad = [], -1.0, None, 0
rng = np.random.default_rng(SEED)
for epoch in range(1, EPOCHS + 1):
    model.train(); t0, losses = time.time(), []
    order = rng.permutation(split_idx["train"])
    for b in range(steps_per_epoch):
        idx = np.sort(order[b * BATCH:(b + 1) * BATCH])
        if len(idx) == 0: break
        x = to_input(torch.from_numpy(images[idx]).to(DEVICE), train=True)
        y = Y_t[idx].to(DEVICE)
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            loss = F.binary_cross_entropy_with_logits(model(x).float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        losses.append(loss.item())
    p_val = predict(split_idx["val"])
    y_val = Y[split_idx["val"]]
    val_loss = float(F.binary_cross_entropy(torch.from_numpy(p_val).clamp(1e-6, 1 - 1e-6), torch.from_numpy(y_val)))
    ap = macro_ap(y_val, p_val)
    history.append(dict(epoch=epoch, train_loss=np.mean(losses), val_loss=val_loss, val_macro_ap=ap,
                        **{f"ap_{l}": average_precision_score(y_val[:, k], p_val[:, k]) for k, l in enumerate(LABELS)}))
    flag = ""
    if ap > best:
        best, bad, flag = ap, 0, "  <- best"
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
    print(f"epoch {epoch:2d} | train loss {np.mean(losses):.4f} | val loss {val_loss:.4f} | "
          f"val macro AP {ap:.4f} | {time.time() - t0:.0f}s{flag}")
    if bad >= PATIENCE:
        print(f"early stop: no improvement for {PATIENCE} epochs"); break

model.load_state_dict(best_state)
hist = pd.DataFrame(history)
hist.to_csv(OUT / "history.csv", index=False)
BEST_EPOCH = int(hist.loc[hist.val_macro_ap.idxmax(), "epoch"])
print(f"best epoch {BEST_EPOCH}: validation macro AP {best:.4f}")
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
axes[0].plot(hist.epoch, hist.train_loss, "o-", color=BLUE, label="train (augmented)")
axes[0].plot(hist.epoch, hist.val_loss, "o-", color=ORANGE, label="validation")
axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend()
axes[1].plot(hist.epoch, hist.val_macro_ap, "o-", color=GREEN)
axes[1].axvline(BEST_EPOCH, color=GREY, ls="--"); axes[1].set_title("Validation macro AP"); axes[1].set_xlabel("epoch")
for l in LABELS:
    axes[2].plot(hist.epoch, hist[f"ap_{l}"], label=l.replace("_", " "))
axes[2].axvline(BEST_EPOCH, color=GREY, ls="--")
axes[2].set_title("Validation AP per finding"); axes[2].set_xlabel("epoch"); axes[2].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.show()
""")

md(r"""
## 7. Choosing decision thresholds on validation

A score is not a diagnosis. To say "suspicious / not suspicious" we need one threshold per finding.
We choose it on the **validation** animals only, as the score that maximises F1 (the balance between finding
positives and avoiding false alarms). The test set has not been looked at yet.
""")
code(r"""
p_val, y_val = predict(split_idx["val"]), Y[split_idx["val"]]
THRESHOLDS = {}
for k, l in enumerate(LABELS):
    prec, rec, thr = precision_recall_curve(y_val[:, k], p_val[:, k])
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    THRESHOLDS[l] = float(thr[np.argmax(f1)])
pd.Series(THRESHOLDS, name="threshold (from validation)").round(3).to_frame()
""")

md(r"""
## 8. Test results (read once)

All numbers below come from test animals that played no part in training, model selection or threshold choice.
95 % confidence intervals are computed by resampling **animals** (not films) 1,000 times, because films of the same
animal are correlated.

How to read them:
* **AP** (area under the precision-recall curve): 1.0 is perfect; a random model scores the prevalence.
* **ROC-AUC**: the probability that a random positive film scores higher than a random negative one (0.5 = coin flip).
* **Sensitivity** = positives found / all positives. **Specificity** = negatives cleared / all negatives.
  **PPV** = how often a "suspicious" flag is right.
""")
code(r"""
test = split_idx["test"]
p_test, y_test = predict(test), Y[test]
animals = meta.loc[test, "group"].values
uniq = np.unique(animals)
members = {a: np.flatnonzero(animals == a) for a in uniq}

def boot_ci(metric, y, p, n=1000, seed=SEED):
    rs, vals = np.random.default_rng(seed), []
    for _ in range(n):
        idx = np.concatenate([members[a] for a in rs.choice(uniq, len(uniq))])
        if 0 < y[idx].sum() < len(idx):
            vals.append(metric(y[idx], p[idx]))
    return np.percentile(vals, [2.5, 97.5])

rows = []
for k, l in enumerate(LABELS):
    y, p, t = y_test[:, k], p_test[:, k], THRESHOLDS[l]
    pred = p >= t
    tp, fp, fn, tn = (pred & (y == 1)).sum(), (pred & (y == 0)).sum(), (~pred & (y == 1)).sum(), (~pred & (y == 0)).sum()
    ap_lo, ap_hi = boot_ci(average_precision_score, y, p)
    auc_lo, auc_hi = boot_ci(roc_auc_score, y, p)
    rows.append(dict(finding=l, positives=int(y.sum()), prevalence=y.mean(),
                     AP=average_precision_score(y, p), AP_lo=ap_lo, AP_hi=ap_hi,
                     AUC=roc_auc_score(y, p), AUC_lo=auc_lo, AUC_hi=auc_hi,
                     sensitivity=tp / (tp + fn), specificity=tn / (tn + fp),
                     PPV=tp / (tp + fp) if tp + fp else np.nan, threshold=t, TP=tp, FP=fp, FN=fn, TN=tn))
res = pd.DataFrame(rows).set_index("finding")
res.to_csv(OUT / "test_metrics.csv")
print(f"Test: {len(test):,} films from {len(uniq)} animals | macro AP {res.AP.mean():.3f} | macro ROC-AUC {res.AUC.mean():.3f}")
res[["positives", "prevalence", "AP", "AP_lo", "AP_hi", "AUC", "AUC_lo", "AUC_hi", "sensitivity", "specificity", "PPV"]].round(3)
""")
code(r"""
order = res.sort_values("AP").index
fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
yy = np.arange(len(order))
axes[0].barh(yy, res.loc[order, "AP"], color=BLUE,
             xerr=[res.loc[order, "AP"] - res.loc[order, "AP_lo"], res.loc[order, "AP_hi"] - res.loc[order, "AP"]], capsize=3)
axes[0].scatter(res.loc[order, "prevalence"], yy, color=RED, marker="|", s=250, zorder=3, label="random model (= prevalence)")
axes[0].set_yticks(yy, [o.replace("_", " ") for o in order]); axes[0].set_xlim(0, 1)
axes[0].set_title("Test AP with 95 % CI"); axes[0].legend(loc="lower right", fontsize=8)
w = 0.38
axes[1].barh(yy + w / 2, res.loc[order, "sensitivity"], w, color=GREEN, label="sensitivity")
axes[1].barh(yy - w / 2, res.loc[order, "specificity"], w, color=GREY, label="specificity")
axes[1].set_yticks(yy, [o.replace("_", " ") for o in order]); axes[1].set_xlim(0, 1)
axes[1].set_title("At the validation-chosen threshold"); axes[1].legend(loc="lower right", fontsize=8)
plt.tight_layout(); plt.show()
""")
code(r"""
fig, axes = plt.subplots(2, len(LABELS), figsize=(3 * len(LABELS), 6))
for k, l in enumerate(LABELS):
    prec, rec, _ = precision_recall_curve(y_test[:, k], p_test[:, k])
    fpr, tpr, _ = roc_curve(y_test[:, k], p_test[:, k])
    axes[0, k].plot(rec, prec, color=BLUE); axes[0, k].axhline(y_test[:, k].mean(), color=RED, ls=":", lw=1)
    axes[0, k].set_title(l.replace("_", "\n"), fontsize=9); axes[0, k].set_xlabel("recall"); axes[0, k].set_ylim(0, 1.02)
    axes[1, k].plot(fpr, tpr, color=ORANGE); axes[1, k].plot([0, 1], [0, 1], color=GREY, ls=":", lw=1)
    axes[1, k].set_xlabel("1 - specificity")
axes[0, 0].set_ylabel("precision"); axes[1, 0].set_ylabel("sensitivity")
fig.suptitle("Precision-recall (top) and ROC (bottom) curves on the test set", fontweight="bold")
plt.tight_layout(); plt.show()
""")
code(r"""
fig, axes = plt.subplots(1, len(LABELS), figsize=(2.6 * len(LABELS), 2.8))
for ax, l in zip(axes, LABELS):
    m = np.array([[res.loc[l, "TN"], res.loc[l, "FP"]], [res.loc[l, "FN"], res.loc[l, "TP"]]])
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(m[i, j]), ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_xticks([0, 1], ["no flag", "flag"]); ax.set_yticks([0, 1], ["absent", "present"])
    ax.set_title(l.replace("_", " "), fontsize=9)
fig.suptitle("Confusion matrices on test films (rows = radiologist label)", fontweight="bold")
plt.tight_layout(); plt.show()
""")

md(r"""
## 9. Subgroups: does the model work equally well for cats, views and scanners?

A model that is good "on average" can still fail a subgroup. Cats are fewer and smaller than dogs;
DV/VD views look very different from laterals; two scanner brands produce different contrast.
Macro AP is averaged over findings with at least 5 positive test films in the subgroup.
""")
code(r"""
sub_rows = []
for col in ["species", "projection", "scanner"]:
    for val in meta.loc[test, col].unique():
        m = (meta.loc[test, col] == val).values
        aps = [average_precision_score(y_test[m, k], p_test[m, k]) for k in range(len(LABELS)) if y_test[m, k].sum() >= 5]
        sub_rows.append(dict(factor=col, group=val, films=int(m.sum()), findings_scored=len(aps),
                             macro_AP=np.mean(aps) if aps else np.nan))
sub = pd.DataFrame(sub_rows)
sub.to_csv(OUT / "test_subgroups.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 3.2))
lab = sub.factor + ": " + sub.group.astype(str) + " (n=" + sub.films.astype(str) + ")"
ax.barh(lab[::-1], sub.macro_AP[::-1], color=[{"species": BLUE, "projection": ORANGE, "scanner": GREEN}[f] for f in sub.factor[::-1]])
ax.axvline(res.AP.mean(), color=GREY, ls="--", lw=1); ax.set_xlim(0, 1); ax.set_xlabel("macro AP")
ax.set_title("Test macro AP by subgroup (dashed = overall)")
plt.tight_layout(); plt.show()
sub.round(3)
""")

md(r"""
## 10. Grad-CAM: where did the network look?

Grad-CAM weights the last convolutional feature maps by how much they push a finding's score up, and draws the
result as a heat map. It is a sanity check, not a segmentation: we want to see heat over the cardiac silhouette
for cardiomegaly, over the pleural space for effusion, and not over labels, markers or the table.
Below: for each finding, the test film where the model was most confident **and** right.
""")
code(r"""
def grad_cam(u8, label_idx, net=None):
    net = net or model
    net.eval(); store = {}
    stage = net.backbone.stages[-1]
    h1 = stage.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h2 = stage.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))
    x = to_input(torch.from_numpy(u8[None].copy()).to(DEVICE)).requires_grad_(True)
    net.zero_grad(); net(x)[0, label_idx].backward()
    h1.remove(); h2.remove()
    w = store["grad"].mean((2, 3), keepdim=True)                          # (1, C, 1, 1)
    cam = F.relu((w * store["act"]).sum(1, keepdim=True))                  # (1, 1, 12, 12)
    cam = F.interpolate(cam, size=u8.shape, mode="bilinear", align_corners=False)[0, 0]
    return (cam / cam.max().clamp(min=1e-8)).detach().cpu().numpy()

fig, axes = plt.subplots(2, len(LABELS), figsize=(2.6 * len(LABELS), 5.6))
for k, l in enumerate(LABELS):
    tp = np.flatnonzero((y_test[:, k] == 1) & (p_test[:, k] >= THRESHOLDS[l]))
    j = tp[np.argmax(p_test[tp, k])] if len(tp) else int(np.argmax(p_test[:, k]))
    img = images[test[j]]
    axes[0, k].imshow(img, cmap="gray"); axes[0, k].set_title(f"{l.replace('_', ' ')}\nscore {p_test[j, k]:.2f}", fontsize=8)
    axes[1, k].imshow(img, cmap="gray"); axes[1, k].imshow(grad_cam(img, k), cmap="jet", alpha=0.4)
    for a in axes[:, k]: a.axis("off")
fig.suptitle("Most confident correct test film per finding, with Grad-CAM", fontweight="bold")
plt.tight_layout(); plt.show()
""")

md(r"""
## 11. Failure cases, shown honestly

The most confident false alarms and the most confident misses tell us more than one more decimal of AP.
Some "false alarms" are disagreements with a single reader's label rather than clear model errors,
which is a known limit of retrospective labels.
""")
code(r"""
fails = []
for k, l in enumerate(LABELS):
    fp = np.flatnonzero((y_test[:, k] == 0) & (p_test[:, k] >= THRESHOLDS[l]))
    fn = np.flatnonzero((y_test[:, k] == 1) & (p_test[:, k] < THRESHOLDS[l]))
    if len(fp): fails.append(("false alarm", l, k, fp[np.argmax(p_test[fp, k])]))
    if len(fn): fails.append(("miss", l, k, fn[np.argmin(p_test[fn, k])]))
fails = fails[:12]
ncols = 6
fig, axes = plt.subplots(math.ceil(len(fails) / ncols), ncols, figsize=(ncols * 2.6, 2.9 * math.ceil(len(fails) / ncols)))
for ax in np.ravel(axes): ax.axis("off")
for ax, (kind, l, k, j) in zip(np.ravel(axes), fails):
    img = images[test[j]]
    ax.imshow(img, cmap="gray"); ax.imshow(grad_cam(img, k), cmap="jet", alpha=0.35)
    ax.set_title(f"{kind}: {l.replace('_', ' ')}\nscore {p_test[j, k]:.2f} (thr {THRESHOLDS[l]:.2f})\nlabel: "
                 f"{meta.loc[test[j], 'tags'].replace('|', ', ')[:30]}", fontsize=7,
                 color=RED if kind == "miss" else ORANGE)
plt.tight_layout(); plt.show()
""")

md(r"""
## 12. Export

The weights are saved in half precision together with everything needed to use them: label names,
validation thresholds, input size and normalisation, and the test metrics.
""")
code(r"""
ckpt = {
    "model_version": "vetxray-chest-7-v1",
    "arch": "convnext_tiny.fb_in22k_ft_in1k",
    "labels": LABELS,
    "thresholds": THRESHOLDS,
    "img_size": IMG,
    "preprocessing": "vxr-pre-1.0: percentile window P0.5-P99.5, bone bright, long side 512, zero pad; then 384 bilinear",
    "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
    "best_epoch": BEST_EPOCH, "val_macro_ap": best,
    "test_metrics": res[["positives", "AP", "AP_lo", "AP_hi", "AUC", "sensitivity", "specificity", "PPV"]].round(4).to_dict("index"),
    "state_dict": {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()},
    "data_credit": "VetXRay, Banzato, Burti, Zotti, Wodzinski, CC BY 4.0, doi:10.5281/zenodo.19051776",
    "disclaimer": "Research model. Not a validated diagnostic device.",
}
torch.save(ckpt, OUT / "vetxray_chest_convnext.pt")
json.dump({k: v for k, v in ckpt.items() if k != "state_dict"}, open(OUT / "model_card.json", "w"), indent=2, default=float)
print(f"saved {OUT / 'vetxray_chest_convnext.pt'} ({(OUT / 'vetxray_chest_convnext.pt').stat().st_size / 1e6:.0f} MB)")
""")
code(r"""
# Sanity check: the half-precision file gives the same answers as the trained model.
re_model = ChestNet(len(LABELS), pretrained=False).to(DEVICE)
re_model.load_state_dict({k: v.float() if v.is_floating_point() else v
                          for k, v in torch.load(OUT / "vetxray_chest_convnext.pt", weights_only=False)["state_dict"].items()})
diff = np.abs(predict(test[:64], re_model) - p_test[:64]).max()
print(f"max score difference after reload: {diff:.4f}")
assert diff < 0.01
""")

md(r"""
## 13. Limitations and what to do next

* **Single centre, two scanners, retrospective labels.** Every film comes from one Italian university hospital.
  Performance on other clinics, digital systems or phone photos of films is unknown and probably lower.
* **One reader's label per film**, no consensus panel. Some "errors" are label noise.
* **Film-level, not study-level.** A radiologist combines the lateral and the DV/VD view; this baseline scores
  each film independently.
* **Rare findings are not covered** (megaesophagus, foreign bodies, hernias, fractures, tracheal collapse...).
  A missing flag never means "normal".
* **Weaker findings.** Mass and interstitial pattern have clearly lower AP than effusion or cardiomegaly; treat their
  scores as weak hints.
* **Earlier work on the same split.** Earlier versions of this project were evaluated on the same test animals.
  This notebook does not tune anything on test, but a fully fresh external test set is still the honest next step.

**Next steps:** fuse the views of one visit; a fresh external test set from another clinic; uncertainty
estimates; a dedicated detection model (boxes) for masses.

*Data credit:* VetXRay, Banzato T., Burti S., Zotti A., Wodzinski M., CC BY 4.0, https://doi.org/10.5281/zenodo.19051776.
This notebook uses a pre-processed derivative; the original authors do not endorse it.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
out = Path(__file__).resolve().parents[1] / "kaggle" / "vetxray_chest_findings.ipynb"
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")

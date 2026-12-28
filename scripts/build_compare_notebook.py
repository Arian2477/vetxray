"""Writes kaggle/vetxray_model_comparison.ipynb.  Run it: python scripts/run_notebook.py [quick] compare"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# VetXRay: which network reads dog and cat chest X-rays best? A fair comparison of 9 models

The first VetXRay notebook trained one network (ConvNeXt-Tiny) to score **7 thoracic findings** on canine and feline
radiographs. This notebook asks two follow-up questions:

1. **Does the architecture matter?** Six well-known ImageNet-pretrained backbones, from the classic ResNet-50 and
   DenseNet-121 (the CheXNet backbone) to vision transformers, trained with **exactly the same recipe**.
2. **Do more parameters help?** The same ConvNeXt design at four sizes (Nano ~15 M, Tiny ~28 M, Small ~50 M,
   Base ~88 M parameters). Only the size changes, so any difference is caused by size.

| | |
|---|---|
| **Data** | VetXRay (Banzato, Burti, Zotti, Wodzinski), CC BY 4.0, [doi:10.5281/zenodo.19051776](https://doi.org/10.5281/zenodo.19051776), 512 px derivative with an animal-level split |
| **Task** | Multi-label: one film -> 7 independent scores |
| **Fairness** | Same split, same 384 px input, same augmentation, same optimiser and schedule, same seed and batch order for every model |
| **Model choice** | By **validation** macro AP only. Test animals are used once, for reporting |
| **Uncertainty** | 95 % intervals and paired differences from an animal-level bootstrap |

> **Not a medical device.** Research and teaching only.

**Contents.** 1 Settings -> 2 Setup -> 3 Data -> 4 Shared pipeline -> 5 Train all models -> 6 Comparison table ->
7 Charts -> 8 Are the differences real? -> 9 Do more parameters help? -> 10 The selected model -> 11 Export -> 12 Limitations
""")

md(r"""
## 1. Settings (change everything here)

Every number that shapes the experiment lives in this one cell. To try your own variant, edit `CONFIG`
and re-run the notebook. Add or remove models in `MODELS`: any `timm` model name works.
""")
code(r"""
CONFIG = dict(
    # ---- data -------------------------------------------------------------------------------------------
    min_train_positives = 100,    # keep a finding only if the training split has at least this many positive films
    img_size            = 384,    # network input in pixels (films are stored at 512); 384 balances detail and speed
    # ---- training: one recipe for every model, so the comparison is fair ---------------------------------
    epochs              = 20,     # maximum passes over the training films
    patience            = 5,      # early stopping: stop after this many epochs without a better validation macro AP
    batch               = 16,     # films per optimiser step (a model may split it into smaller pieces, see 'accum')
    lr_backbone         = 1e-4,   # learning rate of the pre-trained backbone: small, keep what it already knows
    lr_head             = 1e-3,   # learning rate of the new 7-output head: larger, it starts from random weights
    weight_decay        = 0.05,   # AdamW weight decay (regularisation: keeps weights small)
    warmup_epochs       = 1,      # linear learning-rate warm-up, then cosine decay to zero
    dropout             = 0.2,    # dropout on the pooled features, before the head
    # ---- augmentation (training films only; validation and test films are never changed) ------------------
    aug = dict(rotate_deg = 7,      # +-7 degrees: the animal is not perfectly straight
               scale      = 0.08,   # +-8 % zoom: collimation and distance
               shift      = 0.05,   # small translation (fraction of the half-width)
               flip_p     = 0.5,    # left-right mirror: our 7 findings do not depend on the side
               gamma      = 0.15,   # gamma 0.85-1.15: exposure (kV, mAs)
               contrast   = 0.10,   # +-10 % contrast: scanner and processing
               brightness = 0.05),  # +-5 % brightness
    # ---- evaluation ------------------------------------------------------------------------------------------
    bootstrap           = 1000,   # animal-level bootstrap resamples for 95 % confidence intervals
    baseline            = "convnext_tiny",   # reference model for paired differences (the first notebook's model)
    seed                = 42,
)

# key: (timm name, extra create_model arguments, micro-batches per step, group)
#   'accum' > 1 splits the batch into smaller pieces when a model needs more GPU memory; the optimiser still sees 16 films.
MODELS = {
    # --- architectures (roughly the same size class) ---
    "resnet50":        ("resnet50.a1_in1k",                               {},                                  1, "architecture"),
    "densenet121":     ("densenet121.tv_in1k",                            {},                                  1, "architecture"),
    "efficientnet_b3": ("efficientnet_b3.ra2_in1k",                       {},                                  1, "architecture"),
    "convnext_tiny":   ("convnext_tiny.fb_in22k_ft_in1k",                 {},                                  1, "architecture + size"),
    "swin_tiny":       ("swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",  {"img_size": 384, "window_size": 12}, 1, "architecture"),
    "vit_small":       ("vit_small_patch16_384.augreg_in21k_ft_in1k",     {},                                  1, "architecture"),
    # --- the same ConvNeXt design at other sizes ---
    "convnext_nano":   ("convnext_nano.in12k_ft_in1k",                    {},                                  1, "size"),
    "convnext_small":  ("convnext_small.fb_in22k_ft_in1k",                {},                                  1, "size"),
    "convnext_base":   ("convnext_base.fb_in22k_ft_in1k",                 {},                                  2, "size"),
}
""")

md("## 2. Setup")
code(r"""
import os, gc, glob, json, math, time, random, warnings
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
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve

QUICK = os.environ.get("VETXRAY_QUICK") == "1"   # smoke test only: a few batches per model, never a benchmark
if QUICK:
    CONFIG.update(epochs=2, patience=1, bootstrap=50)
MAX_BATCHES = 12 if QUICK else None

def seed_everything(seed=CONFIG["seed"]):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
seed_everything()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Find the data on Kaggle (any attached dataset with vetxray_metadata.csv) or locally (../data).
candidates = [os.environ.get("VETXRAY_DATA", ""), "../data", "data"]
hits = [Path(p) for p in candidates if p and (Path(p) / "vetxray_metadata.csv").exists()]
hits += [Path(p).parent for p in glob.glob("/kaggle/input/**/vetxray_metadata.csv", recursive=True)]
assert hits, "Attach the VetXRay 512 dataset (images_512.npy + vetxray_metadata.csv + cache_index.csv)."
DATA = hits[0]
NPY = next(iter(sorted(DATA.glob("images_512.npy")) + sorted(DATA.glob("**/images_512.npy"))
                + [Path(p) for p in glob.glob("/kaggle/input/**/images_512.npy", recursive=True)]), None)
assert NPY is not None, "images_512.npy not found next to vetxray_metadata.csv"
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else \
      Path("../results/model_comparison_quick" if QUICK else "../results/model_comparison")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 10})
BLUE, ORANGE, GREY, GREEN, RED, PURPLE = "#2a6f97", "#e07a1f", "#9aa5ad", "#2f8f5b", "#c0392b", "#7b4fa0"

print(f"torch {torch.__version__} | timm {timm.__version__} | device {DEVICE}"
      + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
print("data:", DATA, "| output:", OUT, "| quick mode:", QUICK)
""")

md(r"""
## 3. Data, findings and split

Same data preparation as the first notebook: one row per film, the 7 findings with at least 100 positive training films,
and the ready-made **animal-level** split (no animal appears in two partitions, checked below).
""")
code(r"""
meta = pd.read_csv(DATA / "vetxray_metadata.csv")
meta = meta.merge(pd.read_csv(DATA / "cache_index.csv"), on="FileName", how="inner", validate="one_to_one")
meta["tag_list"] = meta["tags"].str.split("|")
images = np.load(NPY, mmap_mode="r")
images = np.ascontiguousarray(images[meta["row"].to_numpy()])     # now images[i] is the film of meta row i
meta["row"] = np.arange(len(meta))

all_tags = sorted({t for ts in meta.tag_list for t in ts} - {"no_finding"})
train_pos = {t: int(meta[meta.split == "train"].tag_list.apply(lambda ts: t in ts).sum()) for t in all_tags}
LABELS = sorted([t for t, n in train_pos.items() if n >= CONFIG["min_train_positives"]], key=lambda t: -train_pos[t])
Y = np.array([[float(l in ts) for l in LABELS] for ts in meta.tag_list], dtype=np.float32)   # (N, 7) multi-hot
split_idx = {s: np.flatnonzero(meta.split.values == s) for s in ["train", "val", "test"]}

groups = {s: set(meta.loc[i, "group"]) for s, i in split_idx.items()}
assert not (groups["train"] & groups["val"] or groups["train"] & groups["test"] or groups["val"] & groups["test"])
print(f"films {len(meta):,} | animals {meta.group.nunique():,} | images {images.shape}")
print("findings:", LABELS)
print({s: f"{len(i):,} films / {len(groups[s]):,} animals" for s, i in split_idx.items()}, "| no animal shared: OK")
""")

md(r"""
## 4. The shared pipeline

Everything below is identical for every model; only the backbone changes.

* **Input:** `uint8` film -> [0, 1] -> (training only) random rotation, zoom, shift, mirror, gamma, contrast, brightness,
  done on the GPU for the whole batch -> resized to 384 px -> grey copied to 3 channels -> normalised with **the
  statistics the backbone was pre-trained with** (ImageNet for most, 0.5 / 0.5 for the ViT).
* **Model:** pre-trained backbone (its ImageNet classifier removed) -> pooled feature vector -> dropout -> linear layer -> 7 logits.
* **Loss:** binary cross-entropy per finding (multi-label: a film can show several findings at once).
* **Optimiser:** AdamW, a 10x smaller learning rate for the backbone than for the head, 1 warm-up epoch, cosine decay,
  mixed precision on the GPU.
* **Model selection:** the epoch with the best **validation macro AP** (mean of the 7 per-finding APs); early stopping.
""")
code(r"""
A = CONFIG["aug"]

def to_input(u8, mean, std, train=False):
    # u8: (B, 512, 512) uint8 on DEVICE  ->  (B, 3, S, S) normalised float
    x = u8.float().div(255).unsqueeze(1)                                            # (B, 1, 512, 512)
    if train:
        B, dev = x.shape[0], x.device
        r = lambda: torch.rand(B, device=dev) * 2 - 1                              # uniform in [-1, 1], one per film
        ang, scale = r() * math.radians(A["rotate_deg"]), 1 + r() * A["scale"]
        flip = torch.where(torch.rand(B, device=dev) < A["flip_p"], -1.0, 1.0)
        cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
        theta = torch.stack([torch.stack([cos * flip, -sin, r() * A["shift"]], 1),
                             torch.stack([sin * flip, cos, r() * A["shift"]], 1)], 1)   # (B, 2, 3) affine matrices
        x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), align_corners=False)
        g = 1 + A["gamma"] * (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1)
        c = 1 + A["contrast"] * (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1)
        b = A["brightness"] * (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1)
        x = ((x.clamp(0, 1).pow(g) - 0.5) * c + 0.5 + b).clamp(0, 1)
    S = CONFIG["img_size"]
    x = F.interpolate(x, size=(S, S), mode="bilinear", antialias=True, align_corners=False)
    return (x.expand(-1, 3, -1, -1) - mean) / std


class ChestNet(nn.Module):
    def __init__(self, timm_name, kwargs, n_labels, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(timm_name, pretrained=pretrained, num_classes=0, **kwargs)
        self.drop = nn.Dropout(CONFIG["dropout"])
        self.head = nn.Linear(self.backbone.num_features, n_labels)
        cfg = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1))

    def forward(self, x):                        # (B, 3, S, S) -> (B, F) -> (B, 7) logits
        return self.head(self.drop(self.backbone(x)))


@torch.no_grad()
def predict(net, idx, batch=32):
    net.eval(); out = []
    for b in range(0, len(idx), batch):
        x = to_input(torch.from_numpy(images[idx[b:b + batch]]).to(DEVICE), net.mean, net.std)
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            out.append(torch.sigmoid(net(x).float()).cpu())
    return torch.cat(out).numpy()

def macro_ap(y, p):
    return float(np.mean([average_precision_score(y[:, k], p[:, k]) for k in range(y.shape[1])]))

Y_t = torch.from_numpy(Y)
""")

code(r"""
def train_one(key):
    timm_name, kwargs, accum, group = MODELS[key]
    seed_everything()                                      # same initial head and the same batch order for every model
    net = ChestNet(timm_name, kwargs, len(LABELS)).to(DEVICE)
    opt = torch.optim.AdamW([{"params": net.backbone.parameters(), "lr": CONFIG["lr_backbone"]},
                             {"params": net.head.parameters(), "lr": CONFIG["lr_head"]}],
                            weight_decay=CONFIG["weight_decay"])
    B = CONFIG["batch"]
    steps = MAX_BATCHES or math.ceil(len(split_idx["train"]) / B)
    total, warm = CONFIG["epochs"] * steps, CONFIG["warmup_epochs"] * steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
                                              else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    rng = np.random.default_rng(CONFIG["seed"])
    history, best, best_state, bad, t_start = [], -1.0, None, 0, time.time()

    for epoch in range(1, CONFIG["epochs"] + 1):
        net.train(); t0, losses = time.time(), []
        order = rng.permutation(split_idx["train"])
        for s in range(steps):
            idx = np.sort(order[s * B:(s + 1) * B])
            if len(idx) == 0: break
            opt.zero_grad(set_to_none=True)
            for part in np.array_split(idx, accum):           # accum > 1: same 16 films, in smaller GPU pieces
                x = to_input(torch.from_numpy(images[part]).to(DEVICE), net.mean, net.std, train=True)
                with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                    loss = F.binary_cross_entropy_with_logits(net(x).float(), Y_t[part].to(DEVICE)) * len(part) / len(idx)
                scaler.scale(loss).backward()
                losses.append(loss.item() * len(idx) / len(part))
            scaler.step(opt); scaler.update(); sched.step()
        p_val = predict(net, split_idx["val"])
        ap = macro_ap(Y[split_idx["val"]], p_val)
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_macro_ap=ap))
        flag = ""
        if ap > best:
            best, bad, flag = ap, 0, "  <- best"
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
        print(f"  {key:16s} epoch {epoch:2d} | train loss {np.mean(losses):.4f} | val macro AP {ap:.4f} | "
              f"{time.time() - t0:.0f}s{flag}")
        if bad >= CONFIG["patience"]:
            break
    train_min = (time.time() - t_start) / 60

    net.load_state_dict(best_state)
    p_val = predict(net, split_idx["val"])
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    t0 = time.time(); p_test = predict(net, split_idx["test"])
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    ms_per_film = 1000 * (time.time() - t0) / len(split_idx["test"])

    row = dict(model=key, timm=timm_name, group=group,
               params_M=sum(p.numel() for p in net.parameters()) / 1e6,
               best_epoch=int(max(history, key=lambda h: h["val_macro_ap"])["epoch"]), epochs_run=len(history),
               train_min=train_min, ms_per_film=ms_per_film,
               val_macro_AP=macro_ap(Y[split_idx["val"]], p_val),
               test_macro_AP=macro_ap(Y[split_idx["test"]], p_test),
               test_macro_AUC=float(np.mean([roc_auc_score(Y[split_idx["test"]][:, k], p_test[:, k]) for k in range(len(LABELS))])),
               **{f"AP_{l}": average_precision_score(Y[split_idx["test"]][:, k], p_test[:, k]) for k, l in enumerate(LABELS)})
    del net, opt, scaler; gc.collect()
    if DEVICE.type == "cuda": torch.cuda.empty_cache()
    return row, history, p_val, p_test, best_state
""")

md(r"""
## 5. Train every model

Each model is trained from its pre-trained weights with the settings above. Results are written to `OUT` after every
model, so a crash late in the run does not lose the earlier ones. On a Kaggle T4 the full run takes about 4-5 hours.
""")
code(r"""
rows, HIST, PVAL, PTEST = [], {}, {}, {}
winner_key, winner_val, winner_state = None, -1.0, None
for key in MODELS:
    print(f"=== {key}  ({MODELS[key][0]})")
    row, hist, p_val, p_test, state = train_one(key)
    rows.append(row); HIST[key], PVAL[key], PTEST[key] = hist, p_val, p_test
    if row["val_macro_AP"] > winner_val:                  # keep only the weights of the best model on VALIDATION
        winner_key, winner_val, winner_state = key, row["val_macro_AP"], state
    del state
    pd.DataFrame(rows).to_csv(OUT / "comparison.csv", index=False)
    np.savez_compressed(OUT / f"preds_{key}.npz", val=p_val, test=p_test)
    print(f"  -> params {row['params_M']:.1f} M | best epoch {row['best_epoch']} | val macro AP {row['val_macro_AP']:.3f} | "
          f"test macro AP {row['test_macro_AP']:.3f} | {row['train_min']:.1f} min\n")
json.dump(HIST, open(OUT / "histories.json", "w"))
res = pd.DataFrame(rows).set_index("model")
print("selected on validation:", winner_key)
""")

md(r"""
## 6. The comparison table

`val macro AP` chose each model's best epoch and, across models, the winner. `test macro AP` and `test macro AUC` are the
honest numbers: test animals played no part in any choice. `ms/film` is inference time on this notebook's GPU.
""")
code(r"""
y_test = Y[split_idx["test"]]
test_animals = meta.loc[split_idx["test"], "group"].values
uniq = np.unique(test_animals)
members = {a: np.flatnonzero(test_animals == a) for a in uniq}

# Paired, animal-level bootstrap: every model is scored on the SAME resampled animals in each round.
rs = np.random.default_rng(CONFIG["seed"])
boot = {k: [] for k in res.index}
for _ in range(CONFIG["bootstrap"]):
    idx = np.concatenate([members[a] for a in rs.choice(uniq, len(uniq))])
    ks = [k for k in range(len(LABELS)) if 0 < y_test[idx, k].sum() < len(idx)]
    for m in res.index:
        boot[m].append(np.mean([average_precision_score(y_test[idx, k], PTEST[m][idx, k]) for k in ks]))
boot = pd.DataFrame(boot)
res["AP_lo"], res["AP_hi"] = boot.quantile(0.025), boot.quantile(0.975)

table = res[["group", "params_M", "best_epoch", "train_min", "ms_per_film", "val_macro_AP",
             "test_macro_AP", "AP_lo", "AP_hi", "test_macro_AUC"]].sort_values("val_macro_AP", ascending=False)
table.to_csv(OUT / "comparison_table.csv")
table.round(3)
""")

md("## 7. Charts")
code(r"""
order = res.sort_values("test_macro_AP").index
colors = [{"architecture": BLUE, "size": ORANGE, "architecture + size": PURPLE}[res.loc[m, "group"]] for m in order]
fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
yy = np.arange(len(order))
axes[0].barh(yy, res.loc[order, "test_macro_AP"], color=colors,
             xerr=[res.loc[order, "test_macro_AP"] - res.loc[order, "AP_lo"], res.loc[order, "AP_hi"] - res.loc[order, "test_macro_AP"]],
             capsize=3)
axes[0].set_yticks(yy, [f"{m}  ({res.loc[m, 'params_M']:.0f} M)" for m in order]); axes[0].set_xlim(0, 1)
axes[0].set_xlabel("test macro AP (95 % animal-level CI)"); axes[0].set_title("Test macro AP per model")
for m in res.index:
    h = pd.DataFrame(HIST[m])
    axes[1].plot(h.epoch, h.val_macro_ap, "o-" if m == winner_key else "-", ms=3, lw=2 if m == winner_key else 1, label=m)
axes[1].set_xlabel("epoch"); axes[1].set_ylabel("validation macro AP"); axes[1].set_title("Learning curves (validation)")
axes[1].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.show()

ap_cols = [f"AP_{l}" for l in LABELS]
heat = res.loc[res.sort_values("test_macro_AP", ascending=False).index, ap_cols]
fig, ax = plt.subplots(figsize=(10, 0.45 * len(heat) + 1.5))
im = ax.imshow(heat.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        v = heat.values[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.6 else "black")
ax.set_xticks(range(len(LABELS)), [l.replace("_", "\n") for l in LABELS], fontsize=8); ax.set_yticks(range(len(heat)), heat.index)
ax.set_title("Test AP per finding and model"); plt.colorbar(im, ax=ax, fraction=0.03)
plt.tight_layout(); plt.show()
""")

md(r"""
## 8. Are the differences real?

Two models can differ by 0.01 AP just because of which animals happened to land in the test set. In every bootstrap
round all models are scored on the same resampled animals, so we can look at the **paired difference** against the
baseline (ConvNeXt-Tiny, the model of the first notebook). If the 95 % interval of the difference contains 0, the data
cannot tell the two models apart.
""")
code(r"""
base = CONFIG["baseline"]
diff = boot.sub(boot[base], axis=0)
paired = pd.DataFrame({"test_macro_AP": res.test_macro_AP, "diff_vs_" + base: res.test_macro_AP - res.loc[base, "test_macro_AP"],
                       "diff_lo": diff.quantile(0.025), "diff_hi": diff.quantile(0.975),
                       "P(better than " + base + ")": (diff > 0).mean()})
paired["verdict"] = np.where(paired.diff_lo > 0, "better", np.where(paired.diff_hi < 0, "worse", "no clear difference"))
paired.loc[base, "verdict"] = "baseline"
paired.sort_values("test_macro_AP", ascending=False).round(3)
""")

md(r"""
## 9. Do more parameters help?

The ConvNeXt series keeps everything fixed except the size of the network. The x-axis is logarithmic: each step is
roughly a doubling of parameters. The other architectures are shown as points for context.
""")
code(r"""
series = [m for m in ["convnext_nano", "convnext_tiny", "convnext_small", "convnext_base"] if m in res.index]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
s = res.loc[series].sort_values("params_M")
axes[0].errorbar(s.params_M, s.test_macro_AP, yerr=[s.test_macro_AP - s.AP_lo, s.AP_hi - s.test_macro_AP],
                 fmt="o-", color=ORANGE, capsize=3, label="ConvNeXt (same design, 4 sizes)")
others = res.drop(index=series)
axes[0].scatter(others.params_M, others.test_macro_AP, color=BLUE, zorder=3, label="other architectures")
for m, r in res.iterrows():
    axes[0].annotate(m, (r.params_M, r.test_macro_AP), textcoords="offset points", xytext=(5, 4), fontsize=7)
axes[0].set_xscale("log"); axes[0].set_xlabel("parameters (millions, log scale)"); axes[0].set_ylabel("test macro AP")
axes[0].set_title("Accuracy vs. size"); axes[0].legend(fontsize=8)
axes[1].scatter(res.ms_per_film, res.test_macro_AP, color=[ORANGE if m in series else BLUE for m in res.index])
for m, r in res.iterrows():
    axes[1].annotate(m, (r.ms_per_film, r.test_macro_AP), textcoords="offset points", xytext=(5, 4), fontsize=7)
axes[1].set_xlabel("inference time per film (ms, this GPU)"); axes[1].set_ylabel("test macro AP")
axes[1].set_title("Accuracy vs. speed")
plt.tight_layout(); plt.show()

if len(series) >= 2:
    small, big = s.index[0], s.index[-1]
    d = boot[big] - boot[small]
    print(f"{small} -> {big}: parameters x{s.loc[big, 'params_M'] / s.loc[small, 'params_M']:.1f}, "
          f"test macro AP {s.loc[small, 'test_macro_AP']:.3f} -> {s.loc[big, 'test_macro_AP']:.3f} "
          f"(paired difference {d.mean():+.3f}, 95 % CI {d.quantile(0.025):+.3f} to {d.quantile(0.975):+.3f})")
    for a, b in zip(s.index[:-1], s.index[1:]):
        d = boot[b] - boot[a]
        print(f"  {a:>15s} -> {b:<15s}: {d.mean():+.3f}  (95 % CI {d.quantile(0.025):+.3f} to {d.quantile(0.975):+.3f}); "
              f"lowest train loss {pd.DataFrame(HIST[a]).train_loss.min():.4f} -> {pd.DataFrame(HIST[b]).train_loss.min():.4f}")
""")

md(r"""
## 10. The selected model

The winner is the model with the best **validation** macro AP (chosen before looking at test). Its decision threshold
per finding is the score that maximises F1 on validation; the test numbers below use those fixed thresholds.
""")
code(r"""
print("selected model:", winner_key, f"(validation macro AP {winner_val:.3f})")
p_val, p_test, y_val = PVAL[winner_key], PTEST[winner_key], Y[split_idx["val"]]
THRESHOLDS, rows_w = {}, []
for k, l in enumerate(LABELS):
    prec, rec, thr = precision_recall_curve(y_val[:, k], p_val[:, k])
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    THRESHOLDS[l] = t = float(thr[np.argmax(f1)])
    y, p = y_test[:, k], p_test[:, k]; pred = p >= t
    tp, fp, fn, tn = (pred & (y == 1)).sum(), (pred & (y == 0)).sum(), (~pred & (y == 1)).sum(), (~pred & (y == 0)).sum()
    rows_w.append(dict(finding=l, positives=int(y.sum()), AP=average_precision_score(y, p), AUC=roc_auc_score(y, p),
                       sensitivity=tp / (tp + fn), specificity=tn / (tn + fp), PPV=tp / (tp + fp) if tp + fp else np.nan,
                       threshold=t))
winner_metrics = pd.DataFrame(rows_w).set_index("finding")
winner_metrics.to_csv(OUT / "winner_test_metrics.csv")
winner_metrics.round(3)
""")

md("## 11. Export")
code(r"""
timm_name, kwargs, _, _ = MODELS[winner_key]
ckpt = {
    "model_version": f"vetxray-chest-7-compare-{winner_key}",
    "arch": timm_name, "arch_kwargs": kwargs,
    "labels": LABELS, "thresholds": THRESHOLDS, "img_size": CONFIG["img_size"],
    "mean": winner_state["mean"].flatten().tolist(), "std": winner_state["std"].flatten().tolist(),
    "config": CONFIG, "val_macro_ap": winner_val,
    "test_metrics": winner_metrics.round(4).to_dict("index"),
    "state_dict": {k: (v.half() if v.is_floating_point() else v) for k, v in winner_state.items()},
    "data_credit": "VetXRay, Banzato, Burti, Zotti, Wodzinski, CC BY 4.0, doi:10.5281/zenodo.19051776",
    "disclaimer": "Research model. Not a validated diagnostic device.",
}
torch.save(ckpt, OUT / f"vetxray_{winner_key}.pt")
json.dump({k: v for k, v in ckpt.items() if k != "state_dict"}, open(OUT / "winner_model_card.json", "w"), indent=2, default=float)

# Sanity check: the saved half-precision file gives the same scores.
re_net = ChestNet(timm_name, kwargs, len(LABELS), pretrained=False).to(DEVICE)
re_net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["state_dict"].items()})
d = np.abs(predict(re_net, split_idx["test"][:64]) - p_test[:64]).max()
print(f"saved {OUT / f'vetxray_{winner_key}.pt'} ({(OUT / f'vetxray_{winner_key}.pt').stat().st_size / 1e6:.0f} MB) | "
      f"max score difference after reload {d:.4f}")
assert d < 0.01
""")

md(r"""
## 12. Limitations

* **One split, one seed.** Each model was trained once. Small differences between models can change with another seed;
  read the paired intervals in section 8, not the third decimal.
* **One recipe for all.** The same learning rates, epochs and augmentation are used for every model, which is fair but
  not optimal for each. Transformers in particular often prefer longer training and stronger regularisation.
* **Small data.** About 5,300 training films. With this much data, larger models tend to memorise the training set
  sooner (compare the training losses in section 9).
* **Single centre, retrospective, one reader per film**, film-level (not study-level) scoring, and only 7 findings: see
  the first notebook. A fresh external test set is the honest next step.

*Data credit:* VetXRay, Banzato T., Burti S., Zotti A., Wodzinski M., CC BY 4.0, https://doi.org/10.5281/zenodo.19051776.
This notebook uses a pre-processed derivative; the original authors do not endorse it.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}})
out = Path(__file__).resolve().parents[1] / "kaggle" / "vetxray_model_comparison.ipynb"
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")

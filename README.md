# VetXRay: AI reading of dog and cat chest X-rays

A multi-label deep-learning model that scores **7 thoracic findings** on canine and feline radiographs, with a strict
input gate that rejects anything that is not a chest film, a fair comparison of 9 network architectures and sizes,
and a small web app.

> **Research and teaching project. Not a medical device.** Do not use it to diagnose, treat or triage animals.

**Live demo:** the project page (`docs/`, GitHub Pages) lets you upload a chest film and runs the model **in your
browser** (ONNX Runtime Web; the image is never uploaded).
**Data:** [Kaggle dataset](https://www.kaggle.com/datasets/aliranjbar333/vetxray-512-dog-and-cat-thoracic-x-rays) · **Original data:** [Zenodo](https://doi.org/10.5281/zenodo.19051776)

## Results (ConvNeXt-Tiny, held-out test animals)

Test set: 1,156 films from 375 animals never seen in training. Thresholds were fixed on validation.
Macro AP **0.520**, macro ROC-AUC **0.867**.

| finding | test positives | AP | AP 95% CI | ROC-AUC | sensitivity | specificity |
|---|---|---|---|---|---|---|
| pleural effusion | 70 | 0.77 | 0.61–0.89 | 0.98 | 0.77 | 0.98 |
| cardiomegaly | 262 | 0.74 | 0.64–0.81 | 0.87 | 0.65 | 0.93 |
| alveolar pattern | 153 | 0.68 | 0.58–0.77 | 0.91 | 0.75 | 0.91 |
| pneumothorax | 28 | 0.62 | 0.34–0.83 | 0.95 | 0.64 | 0.98 |
| bronchial pattern | 104 | 0.39 | 0.28–0.50 | 0.79 | 0.39 | 0.93 |
| interstitial pattern | 58 | 0.23 | 0.13–0.38 | 0.81 | 0.50 | 0.90 |
| mass | 64 | 0.21 | 0.11–0.35 | 0.76 | 0.17 | 0.99 |

AP (area under the precision-recall curve) is the main metric because most findings are rare: a random model scores
the prevalence, not 0.5. Findings with fewer than 100 positive training films were not modelled.

## Model comparison

Nine ImageNet-pretrained backbones were trained with one identical recipe (`notebooks/vetxray_model_comparison.ipynb`). The winner is chosen on **validation**; test is reported once. CIs are from a paired, animal-level bootstrap (1,000 resamples).

| model | group | params | val macro AP | test macro AP | 95% CI | vs ConvNeXt-Tiny (paired 95% CI) | test macro AUC | ms / film |
|---|---|---|---|---|---|---|---|---|
| swin_tiny | architecture | 28 M | 0.561 | 0.573 | 0.524–0.622 | +0.019 (-0.013 to +0.063): no clear difference | 0.884 | 8.5 |
| convnext_base | size | 88 M | 0.570 | 0.561 | 0.497–0.615 | +0.008 (-0.021 to +0.036): no clear difference | 0.889 | 10.8 |
| convnext_tiny | architecture + size | 28 M | 0.570 | 0.553 | 0.496–0.604 | reference | 0.880 | 5.3 |
| densenet121 | architecture | 7 M | 0.563 | 0.548 | 0.497–0.600 | -0.005 (-0.035 to +0.034): no clear difference | 0.878 | 4.8 |
| convnext_small | size | 49 M | 0.546 | 0.533 | 0.480–0.590 | -0.021 (-0.047 to +0.014): no clear difference | 0.883 | 7.8 |
| convnext_nano | size | 15 M | 0.545 | 0.527 | 0.477–0.584 | -0.026 (-0.062 to +0.018): no clear difference | 0.871 | 3.8 |
| efficientnet_b3 | architecture | 11 M | 0.532 | 0.519 | 0.470–0.571 | -0.034 (-0.069 to +0.011): no clear difference | 0.853 | 4.1 |
| vit_small | architecture | 22 M | 0.506 | 0.482 | 0.427–0.536 | -0.071 (-0.110 to -0.030): worse | 0.868 | 3.4 |
| resnet50 | architecture | 24 M | 0.499 | 0.479 | 0.425–0.542 | -0.075 (-0.115 to -0.030): worse | 0.859 | 3.8 |

**Does a bigger network help?** Not clearly. Inside the ConvNeXt family, going from Nano (15 M) to Base (88 M, ×5.9 parameters) moved test macro AP from 0.527 to 0.561, but the paired 95 % interval of that gain (−0.009 to +0.068) includes zero, and the curve is not monotonic: Small (50 M) scored below Tiny (28 M). For Small and Base the validation score peaked at epoch 4 and then fell while the training loss kept dropping (over-fitting): with about 5,000 training films, extra capacity buys little. **Architecture mattered more than size:** ResNet-50 and ViT-Small were clearly worse than ConvNeXt-Tiny, while Swin-Tiny, ConvNeXt-Base and DenseNet-121 (7 M) were statistically indistinguishable from it. The app keeps ConvNeXt-Tiny: statistically tied with the best, at half the latency of Base.

## Input gate

Through the real upload path of the app: 99.9% of test chest films accepted; rotated (90/180/270°) and negative films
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
[doi:10.5281/zenodo.19051776](https://doi.org/10.5281/zenodo.19051776). This project uses a pre-processed derivative; the original authors do not endorse it.
Code: MIT licence (see `LICENSE`).

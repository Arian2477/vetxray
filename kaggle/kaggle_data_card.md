## A ready-to-train version of the VetXRay thoracic radiograph dataset

This is a **preprocessed derivative** of the public VetXRay dataset (dog and cat chest X-rays, University of Padua),
released by its authors on Zenodo under **CC BY 4.0**: https://zenodo.org/records/19051776 (DOI 10.5281/zenodo.19051776).
All credit for the images and the radiologists' labels goes to the original authors. This version only changes the format and adds a split.

**What this version adds**

- **One file, ready to train:** 7,648 films as a single `uint8` array `(7648, 512, 512)`, about 2 GB instead of about 70 GB of DICOMs.
- **Consistent preprocessing (`vxr-pre-1.0`):** robust percentile window (P0.5–P99.5), MONOCHROME1 inverted so bone is always bright, long side resized to 512 px (Lanczos), zero-padded to a square.
- **Animal-level split:** `train` / `val` / `test` (about 70 / 15 / 15 %), stratified by label. No animal appears in more than one partition, so test scores are not inflated by near-duplicate views of the same patient.
- **Curated:** films the curators marked `exclude` (mostly whole-body or thorax + abdomen views) are left out.
- **Anonymous:** no patient or owner names and no patient IDs. `group` is a shuffled integer.

## Files

| file | content |
|---|---|
| `images_512.npy` | `uint8` array, shape (7648, 512, 512) |
| `vetxray_metadata.csv` | one row per film: `FileName, species, breed, projection, quality, tags, scanner, PhotometricInterpretation, BitsStored, Rows, Columns, StudyDate, group, split` |
| `cache_index.csv` | `FileName, row`: the row of `images_512.npy` that holds each film |
| `DATASET_DESCRIPTION.md` | dataset card and attribution |

`tags` is a `|`-separated list from the official 17-finding vocabulary, or `no_finding`.
The dataset has 5,997 dog and 1,651 cat films from 2,505 animals, in lateral (LL), DV and VD projections.

## Quick start

```python
import numpy as np, pandas as pd, glob
root = glob.glob("/kaggle/input/**/vetxray_metadata.csv", recursive=True)[0].rsplit("/", 1)[0]
meta = pd.read_csv(f"{root}/vetxray_metadata.csv").merge(pd.read_csv(f"{root}/cache_index.csv"), on="FileName")
images = np.load(glob.glob("/kaggle/input/**/images_512.npy", recursive=True)[0], mmap_mode="r")
film = images[meta.loc[0, "row"]]          # always index the array through the `row` column
```

> The array is stored in its own order. Use `meta["row"]` to find each film's image. Do not assume that row *i* of the table is image *i*.

## Intended use

Research, teaching and method comparison for veterinary imaging AI. **Not for clinical use.**

## Citation

Please cite the original dataset and the publications listed on its Zenodo record. Changes were made in this derivative, and the original authors do not endorse it.

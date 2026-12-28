# VetXRay 512 px cache + anonymous metadata (dog & cat thoracic radiographs)

Preprocessed derivative of the **VetXRay** veterinary thoracic radiograph dataset
(Zenodo, DOI 10.5281/zenodo.19051776, <https://zenodo.org/records/19051776>), released under **CC BY 4.0**.

**Attribution.** Original data: the VetXRay authors, as listed on the Zenodo record above (CC BY 4.0,
<https://creativecommons.org/licenses/by/4.0/>). This derivative converts the DICOM images to 8-bit,
512 x 512 letterboxed arrays and adds a split/group table. Changes were made; the original authors do not endorse
this derivative. Please cite the original dataset record and the associated publications listed on it.

## Files
| file | content |
|---|---|
| `images_512.npy` | `uint8` array, shape (7648, 512, 512). Robust percentile window (P0.5-P99.5), MONOCHROME1 inverted so bone is bright, long side resized to 512 (Lanczos), zero-padded to a square. Preprocessing version `vxr-pre-1.0`. |
| `cache_index.csv` | `FileName,row` - maps the original DICOM file name to the row of `images_512.npy`. |
| `vetxray_metadata.csv` | One row per included image: `FileName, species, breed, projection, quality, tags, scanner, PhotometricInterpretation, BitsStored, Rows, Columns, StudyDate, group, split`. |

## Notes
* 7,648 included images (5,997 dogs, 1,651 cats); `tags` is a `|`-separated list from the official 17-finding vocabulary plus `no_finding`.
* `group` is an anonymous integer (2,505 animal groups, shuffled labels). `split` (`train`/`val`/`test`, about 70/15/15 of images) is
  animal-level and label-stratified: no group crosses partitions.
* No patient or owner names and no PatientID are included. The DICOM files themselves are not included.
* `Rows`, `Columns`, `BitsStored`, `PhotometricInterpretation` describe the **original** DICOMs, not the cached arrays.
* Intended for research and method comparison only - not for clinical use.

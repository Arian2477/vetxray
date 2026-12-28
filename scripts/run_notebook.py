"""Execute a Kaggle notebook locally and save it with outputs.

Usage: python scripts/run_notebook.py [quick] [compare]
  quick    smoke test (a few batches per model); the result goes to results/, the source notebook is left untouched
  compare  run kaggle/vetxray_model_comparison.ipynb instead of kaggle/vetxray_chest_findings.ipynb
"""
import os, sys, time
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
args = set(sys.argv[1:])
name = "vetxray_model_comparison" if "compare" in args else "vetxray_chest_findings"
src = root / "kaggle" / f"{name}.ipynb"
quick = "quick" in args
os.environ["VETXRAY_QUICK"] = "1" if quick else "0"
nb = nbformat.read(src, as_version=4)
t = time.time()
NotebookClient(nb, timeout=6 * 3600, kernel_name="python3", resources={"metadata": {"path": str(src.parent)}}).execute()
dest = root / "results" / f"quick_smoke_{name}.ipynb" if quick else src
nbformat.write(nb, dest)
print(f"executed in {(time.time() - t) / 60:.1f} min -> {dest}")

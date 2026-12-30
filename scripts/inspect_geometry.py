"""Validation crops for understanding errors; never used as test predictions."""
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import geometry_hw2 as geom
import optimize_hw2 as v2

entries = v2.read(ROOT / "results/denoise_geometry42/validation_components.json")
truth = np.load(v2.CACHE / "truth.npy", mmap_mode="r")
images = np.load(v2.CACHE / "images.npy", mmap_mode="r")
residuals = np.load(v2.CACHE / "denoise_seed42.npy", mmap_mode="r")
fitting = list(range(200)) + list(range(210, 350))
model = geom.fit_calibration(entries, fitting, "quadratic")
fig, axes = plt.subplots(6, 4, figsize=(9, 12))
for row, index in enumerate(range(200, 206)):
    center = np.array(entries[index]["label_geometry"]["center"]).astype(int)
    y0, x0 = np.maximum(center-65, 0)
    y1, x1 = np.minimum(center+65, 512)
    prediction = geom.corrected_prediction(entries[index], model, "quadratic")
    values = [images[index], np.abs(residuals[index]), truth[index], prediction]
    for col, value in enumerate(values):
        axes[row, col].imshow(value[y0:y1, x0:x1], cmap="magma" if col == 1 else "gray", vmin=0, vmax=.3 if col==1 else 1)
        axes[row, col].axis("off")
for ax, title in zip(axes[0], ["Validation crop", "Denoising residual", "Weak ellipse", "Predicted ellipse"]):
    ax.set_title(title)
fig.tight_layout()
fig.savefig(ROOT / "results/denoise_geometry42/diagnostic_crops.png", dpi=160)

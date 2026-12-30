"""Visualize measured round-2 validation and fixed Test examples."""
from pathlib import Path
import os
import sys
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import hw2
import optimize_hw2 as opt


def main():
    comparisons = []
    original = opt.read(hw2.RESULTS / "compact_fullres" / "result.json")["calibration"]["selected"]
    settings = {"kind": "absolute", "window": original["smoothing"], "border": 0,
                "threshold": original["threshold"]}
    residuals = np.load(opt.CACHE / "signed.npy", mmap_mode="r")
    truth = np.load(opt.CACHE / "truth.npy", mmap_mode="r")
    _, tuning, confirmation = opt.split_validation()
    row = {"label": "第一輪絕對殘差", "settings": settings}
    for label, indices in (("tuning", tuning), ("confirmation", confirmation)):
        count = np.zeros(4, np.int64)
        for i in indices:
            count += opt.direct_metrics(opt.predict(residuals[i], settings), truth[i])
        row[label] = hw2.confusion_metrics(*count)
    comparisons.append(row)
    for name, filename in (("RMS 與邊緣抑制", "score_selected.json"), ("初步橢圓區域", "region_selected.json"),
                           ("細調區域篩選", "region_refine_selected.json")):
        comparisons.append({"label": name, **opt.read(opt.OUT / filename)})
    for row in comparisons:
        counts = [row["tuning"][k] + row["confirmation"][k] for k in ("tp", "fp", "fn", "tn")]
        row["combined"] = hw2.confusion_metrics(*counts)
    hw2.write_json(opt.OUT / "summary.json", {"comparisons": comparisons,
                    "search_counts": {"scores": 60, "regions": 96, "region_refinements": 72}})
    destination = hw2.RESULTS / "figures"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.5, 3.3))
    x = np.arange(len(comparisons))
    for offset, label, color in ((-.18, "tuning", "#2E6385"), (.18, "confirmation", "#A95735")):
        bars = ax.bar(x + offset, [row[label]["f1"] for row in comparisons], .36, label=label.title(), color=color)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.set_xticks(x, ["Round 1", "RMS + border", "Region ellipse", "Refined regions"])
    ax.set_ylim(0, .9)
    ax.set_ylabel("Validation pixel F1")
    ax.legend(loc="upper left", ncols=2)
    fig.tight_layout()
    fig.savefig(destination / "optimization_validation.png", dpi=170)
    plt.close(fig)
    samples = np.load(opt.OUT / "test_examples.npz")
    records = opt.read(hw2.RESULTS / "splits.json")["test"]
    fig, axes = plt.subplots(3, 5, figsize=(10.6, 6.3))
    for i, index in enumerate(samples["indices"]):
        images = [samples["image"][i], np.abs(samples["residual"][i]), samples["truth"][i],
                  samples["previous"][i], samples["prediction"][i]]
        for j, value in enumerate(images):
            axes[i, j].imshow(value, cmap="magma" if j == 1 else "gray", vmin=0, vmax=.2 if j == 1 else 1)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
        axes[i, 0].set_ylabel(Path(records[index]["image"]).name, fontsize=10)
    for ax, title in zip(axes[0], ["Image", "AE residual", "Weak mask", "Round 1", "Optimized"]):
        ax.set_title(title)
    fig.tight_layout(pad=.6)
    fig.savefig(destination / "optimization_test_examples.png", dpi=170)
    plt.close(fig)
    print(json.dumps({"validation": [row["combined"]["f1"] for row in comparisons], "figures": str(destination)}))


if __name__ == "__main__":
    main()

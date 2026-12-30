"""Create scientific figures directly from measured results and test predictions."""

from pathlib import Path
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import hw2


ORDER = [config.name for config in hw2.CONFIGS]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    destination = hw2.RESULTS / "figures"
    destination.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    experiments = {name: read(hw2.RESULTS / name / "result.json") for name in ORDER}
    values = [experiments[name]["calibration"]["selected"]["f1"] for name in ORDER]
    figure, axes = plt.subplots(figsize=(9.4, 3.1))
    colors = ["#9BA8B6"] * 7 + ["#27658D"] * 3
    bars = axes.bar([f"E{i}" for i in range(len(ORDER))], values, color=colors)
    axes.bar_label(bars, labels=[f"{value:.3f}" for value in values], padding=3, fontsize=9)
    axes.set_ylim(0, max(0.1, max(values) * 1.24))
    axes.set_ylabel("Validation pixel F1")
    axes.set_xlabel("Experiment (E0-E6: 128 px, E7-E9: 512 px)")
    figure.tight_layout()
    figure.savefig(destination / "validation_comparison.png", dpi=170)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(10, 3.0), sharey=False)
    for index, name in enumerate(ORDER[-3:]):
        history = read(hw2.RESULTS / name / "history.json")
        epochs = [row["epoch"] for row in history]
        axes[index].plot(epochs, [row["train_objective"] for row in history], label="Train MSE", color="#27658D")
        axes[index].plot(epochs, [row["validation_mse"] for row in history], label="Validation MSE", color="#AF5C37")
        axes[index].set_title(f"E{index + 7}: " + name.replace("sample_fullres_sigmoid", "sigmoid output").replace("sample_fullres", "sample 512").replace("compact_fullres", "compact 512"), fontsize=11)
        axes[index].set_xlabel("Epoch")
        axes[index].set_yscale("log")
        axes[index].grid(alpha=0.15)
    axes[0].set_ylabel("MSE (log scale)")
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(destination / "learning_curves.png", dpi=170)
    plt.close(figure)

    selection = read(hw2.RESULTS / "selection.json")
    name = selection["selected"]
    evaluation = read(hw2.RESULTS / name / "test.json")
    records = read(hw2.RESULTS / "splits.json")["test"]
    examples = np.load(hw2.RESULTS / name / "test_examples.npz")
    residuals = examples["residuals"]
    normal = [i for i, record in enumerate(records) if not record["defective"]][0]
    defects = [i for i, record in enumerate(records) if record["defective"]][:2]
    chosen = [normal] + defects
    assert chosen == examples["indices"].tolist()
    selected_scores = next(hw2.full_resolution_scores(residuals, evaluation["smoothing"]))[1]
    figure, axes = plt.subplots(3, 4, figsize=(9.4, 6.7))
    for row, index in enumerate(chosen):
        record = records[index]
        original = np.asarray(Image.open(ROOT / record["image"]).convert("L"))
        truth = (np.asarray(Image.open(ROOT / record["mask"]).convert("L")) > 0
                 if record["mask"] else np.zeros((512, 512), dtype=bool))
        score = selected_scores[row]
        values = [original, score, truth, score >= evaluation["threshold"]]
        for column, value in enumerate(values):
            axes[row, column].imshow(value, cmap="magma" if column == 1 else "gray",
                                    vmin=0, vmax=(max(evaluation["threshold"] * 3, 0.01) if column == 1 else (255 if column == 0 else 1)))
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
        axes[row, 0].set_ylabel(Path(record["image"]).name + ("\nDefective" if record["defective"] else "\nNormal"), fontsize=9)
    for axis, label in zip(axes[0], ["Original", "Residual", "Ground truth", "Prediction"]):
        axis.set_title(label, fontsize=11)
    figure.tight_layout(pad=0.6)
    figure.savefig(destination / "test_examples.png", dpi=170)
    plt.close(figure)
    print(destination)


if __name__ == "__main__":
    main()

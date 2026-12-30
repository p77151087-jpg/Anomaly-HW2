"""Checks that prevent mask-as-input, split leakage and incorrect pixel F1."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from torchvision.datasets import ImageFolder
import hw2


def main():
    splits = hw2.create_splits()
    audit = {"split_sizes": {key: len(value) for key, value in splits.items() if isinstance(value, list)},
             "sample_imagefolder": {}}
    for split in ("Train", "Test"):
        dataset = ImageFolder(hw2.ROOT / "data" / "Class8" / split)
        audit["sample_imagefolder"][split] = {
            "count": len(dataset), "classes": dataset.classes,
            "first_path": Path(dataset.samples[0][0]).relative_to(hw2.ROOT).as_posix(),
            "all_inputs_are_masks": all(Path(path).parent.name == "Label" for path, _ in dataset.samples)}
        assert audit["sample_imagefolder"][split]["all_inputs_are_masks"]
    assert len(splits["train_normal"]) == 800
    assert all("/Label/" not in record["image"] for record in splits["train_normal"])
    _, masks = hw2.load_arrays(splits["validation_defective"][:2], 128, masks=True)
    assert masks.dtype == bool and masks.shape == (2, 512, 512)
    assert all(mask.any() for mask in masks)
    labels = np.array([1, 1, 1, 0, 0, 0, 0, 0], dtype=bool)
    prediction = np.array([1, 1, 0, 1, 0, 0, 0, 0], dtype=bool)
    metrics = hw2.confusion_metrics(2, 1, 1, 4)
    for key, function in [("f1", f1_score), ("precision", precision_score),
                          ("recall", recall_score), ("accuracy", accuracy_score)]:
        assert abs(metrics[key] - function(labels, prediction)) < 1e-12
    assert hw2.confusion_metrics(0, 0, 0, 100)["f1"] == 0
    assert hw2.confusion_metrics(0, 0, 0, 100)["accuracy"] == 1
    residuals = np.zeros((2, 16, 16), dtype=np.float32)
    residuals[0, 4:9, 6:11] = 0.8
    truth = np.zeros((2, 512, 512), dtype=bool)
    for start, scores in hw2.full_resolution_scores(residuals, 1):
        truth[start:start + len(scores)] = scores >= 0.4
    calibration = hw2.calibrate(residuals, truth)["selected"]
    exact = hw2.score_masks(residuals, truth, calibration["smoothing"], calibration["threshold"])
    assert calibration["tp"] == exact["tp"]
    assert calibration["fp"] == exact["fp"]
    assert calibration["fn"] == exact["fn"]
    assert exact["f1"] > 0.99
    constant = np.full((1, 512, 512), 0.25, dtype=np.float32)
    for size in (17, 25, 33):
        filtered = next(hw2.full_resolution_scores(constant, size))[1]
        assert np.allclose(filtered, constant, atol=1e-7)
    impulse = np.zeros((1, 512, 512), dtype=np.float32)
    impulse[0, 256, 256] = 1
    filtered = next(hw2.full_resolution_scores(impulse, 17))[1]
    assert abs(float(filtered.sum()) - 1) < 1e-6
    assert abs(float(filtered[0, 256, 256]) - 1 / (17 * 17)) < 1e-7
    audit["metric_checks"] = "passed: scikit-learn agreement, all-normal case, calibration/evaluation consistency"
    hw2.write_json(hw2.RESULTS / "data_audit.json", audit)
    print(audit)


if __name__ == "__main__":
    main()

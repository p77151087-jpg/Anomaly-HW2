"""Meaningful round-3 checks: corruption determinism and fold/label isolation."""
import copy
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from sklearn.metrics import f1_score
import hw2
import optimize_hw2 as v2
import geometry_hw2 as geom
import denoise_hw2 as dae
import ensemble_hw2 as ensemble

hw2.seed_everything()
clean = torch.full((2, 1, 64, 64), .5)
a, mask_a = dae.corrupt(clean, torch.Generator().manual_seed(42))
b, mask_b = dae.corrupt(clean, torch.Generator().manual_seed(42))
assert torch.equal(a, b) and torch.equal(mask_a, mask_b)
assert 0 <= a.min() and a.max() <= 1 and not torch.equal(a, clean)
model = dae.DenoisingAutoencoder()
assert torch.equal(model(clean), clean)  # Zero-initialized residual head.
assert np.allclose(ensemble.combine(np.ones(10)*.2, np.ones(10)*.05, np.ones(10)*.05), .1)
audit = v2.read(hw2.RESULTS / "round3_data_audit.json")
assert not audit["exact_file_duplicates_between_groups"]
entries = v2.read(hw2.RESULTS / "ensemble_geometry/validation_components.json")
cv = v2.read(hw2.RESULTS / "ensemble_geometry/nested_cv.json")
seen = []
for fold in cv["folds"]:
    fitting, held_out = set(fold["fitting_images"]), set(fold["held_out_images"])
    assert not fitting.intersection(held_out)
    assert len(fitting) == 280 and len(held_out) == 70
    seen += list(held_out)
assert len(seen) == len(set(seen)) == 350
geom.MIN_AREA, geom.MIN_ELONGATION = 12, 1.5
calibration = geom.fit_calibration(entries, np.arange(200, 300), "quadratic")
entry = entries[300]
original = geom.corrected_prediction(entry, calibration, "quadratic")
stripped = geom.corrected_prediction({"components": entry["components"]}, calibration, "quadratic")
assert np.array_equal(original, stripped)
changed = copy.deepcopy(entry)
changed["label_geometry"] = {"center": [-999, -999], "axes": [500, 500]}
changed["image"] = "not_an_input.PNG"
assert np.array_equal(original, geom.corrected_prediction(changed, calibration, "quadratic"))
truth = np.load(v2.CACHE / "truth.npy", mmap_mode="r")[300]
measured = hw2.confusion_metrics(*v2.direct_metrics(original, truth))
assert abs(measured["f1"] - f1_score(truth.ravel(), original.ravel(), zero_division=0)) < 1e-12
result = {"passed": True, "test_loaded": False,
          "checks": ["seeded synthetic corruption deterministic", "input range and shape", "normal identity at initialization",
                     "fixed ensemble arithmetic", "exact duplicate audit", "disjoint outer folds and full coverage",
                     "prediction ignores labels and image paths", "scikit-learn pixel F1 parity"]}
hw2.write_json(hw2.RESULTS / "round3_verification.json", result)
print(json.dumps(result))

"""Check region geometry, no-defect behavior and real validation metric parity."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hw2
import optimize_hw2 as opt


def main():
    score = np.zeros((512, 512), np.float32)
    score[100:103, 200:241] = .1
    score[300, 300] = .2  # A single noisy pixel must be rejected.
    components = opt.extract_components(score, .05)
    assert len(components) == 1
    prediction = opt.ellipse_prediction(components, 12, 8, 8)
    assert prediction[101, 220] and prediction[101, 245]
    assert prediction[108, 220] and not prediction[115, 220]
    assert not prediction[300, 300]
    shifted = np.roll(score, (30, 40), axis=(0, 1))
    shifted_prediction = opt.ellipse_prediction(opt.extract_components(shifted, .05), 12, 8, 8)
    assert np.array_equal(shifted_prediction, np.roll(prediction, (30, 40), axis=(0, 1)))
    assert not opt.ellipse_prediction([], 12, 8, 8).any()
    # Constant residuals have a known RMS and average; opposite signs must not cancel RMS.
    constant = np.full((512, 512), -.04, np.float32)
    assert np.allclose(opt.score_map(constant, "squared", 5), .04)
    assert np.allclose(opt.score_map(constant, "absolute", 25), .04)
    assert not opt.score_map(constant, "positive", 25).any()
    for filename in ("score_selected.json", "region_selected.json", "region_refine_selected.json"):
        settings = opt.read(opt.OUT / filename)
        residuals = np.load(opt.CACHE / "signed.npy", mmap_mode="r")
        truth = np.load(opt.CACHE / "truth.npy", mmap_mode="r")
        _, tuning, confirmation = opt.split_validation()
        for subset, indices in (("tuning", tuning), ("confirmation", confirmation)):
            counts = np.zeros(4, dtype=np.int64)
            for i in indices:
                prediction = opt.predict(residuals[i], settings)
                counts += opt.direct_metrics(prediction, truth[i])
            measured = hw2.confusion_metrics(*counts)
            assert all(measured[k] == settings[subset][k] for k in ("tp", "fp", "fn", "tn"))
        measured_f1 = f1_score(truth[200].ravel(), opt.predict(residuals[200], settings).ravel(), zero_division=0)
        assert abs(measured_f1 - hw2.confusion_metrics(*opt.direct_metrics(opt.predict(residuals[200], settings), truth[200]))["f1"]) < 1e-12
    audit = {"passed": True, "checks": ["ellipse orientation", "translation invariance", "isolated noise rejection",
             "empty predictions", "RMS residual values", "all selected tuning/confirmation confusion counts reproduced",
             "scikit-learn F1 parity"], "test_loaded": False}
    hw2.write_json(opt.OUT / "verification.json", audit)
    print(json.dumps(audit))


if __name__ == "__main__":
    main()

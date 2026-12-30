"""Freeze and evaluate round-3 models after nested validation; no test tuning."""
from __future__ import annotations
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold
import torch

import hw2
import optimize_hw2 as v2
import geometry_hw2 as geom
import denoise_hw2 as dae
import ensemble_hw2 as ensemble

OUT = hw2.RESULTS / "optimization_v3"
SOURCES = ["hw2.py", "optimize_hw2.py", "geometry_hw2.py", "denoise_hw2.py", "ensemble_hw2.py", "round3_hw2.py"]
CANDIDATES = ["geometry_pose_original", "denoise_geometry42_high", "denoise_geometry123_high",
              "denoise_pose42", "geometry_trees_original", "denoise_trees42", "ensemble_geometry"]


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


class FrozenRegressor:
    def __init__(self, specification):
        self.spec = specification

    def predict(self, x):
        x = (np.asarray(x) - self.spec["mean"]) / self.spec["scale"]
        return x @ np.asarray(self.spec["coefficients"]).T + self.spec["intercept"]


def freeze():
    OUT.mkdir(exist_ok=True)
    if (OUT / "test.json").exists():
        print("Existing Test evidence retained; no refreeze", flush=True)
        return
    reports = []
    for name in CANDIDATES:
        result = v2.read(hw2.RESULTS / name / "nested_cv.json")
        maximum_gap = max(r["fit_metrics"]["f1"] - r["held_out_metrics"]["f1"] for r in result["folds"])
        pooled_fit = hw2.confusion_metrics(*(sum(r["fit_metrics"][key] for r in result["folds"]) for key in ("tp", "fp", "fn", "tn")))
        reports.append({"name": name, "out_of_fold": result["out_of_fold"], "pooled_fit": pooled_fit,
                        "maximum_fold_gap": maximum_gap,
                        "eligible": maximum_gap <= .10,
                        "reason": "retained" if maximum_gap <= .10 else "rejected: fitting minus held-out F1 exceeds 0.10 in a fold"})
    selected = max((r for r in reports if r["eligible"]), key=lambda r: r["out_of_fold"]["f1"])
    directory = hw2.RESULTS / selected["name"]
    settings = v2.read(directory / "extraction.json")
    geom.MIN_AREA, geom.MIN_ELONGATION = settings["min_area"], settings["min_elongation"]
    entries = v2.read(directory / "validation_components.json")
    truth = np.load(v2.CACHE / "truth.npy", mmap_mode="r")
    labels = np.array([e["defective"] for e in entries])
    folds = list(StratifiedKFold(3, shuffle=True, random_state=20261007).split(np.arange(len(entries)), labels))
    forms = ("linear", "quadratic", "curvature", "pose")
    comparison = []
    for form in forms:
        counts = np.zeros(4, np.int64)
        for training, validation in folds:
            calibration = geom.fit_calibration(entries, training, form)
            counts += geom.metric_on(entries, truth, validation, calibration, form)
        comparison.append({"form": form, **hw2.confusion_metrics(*counts)})
    form = max(comparison, key=lambda r: r["f1"])["form"]
    model = geom.fit_calibration(entries, np.arange(len(entries)), form)
    scaler, ridge = model.steps[0][1], model.steps[1][1]
    specification = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                     "coefficients": ridge.coef_.tolist(), "intercept": ridge.intercept_.tolist()}
    frozen = FrozenRegressor(specification)
    x = np.array([geom.features(c, form) for e in entries for c in e["components"]])
    assert np.allclose(model.predict(x), frozen.predict(x), rtol=1e-11, atol=1e-11)
    # Prediction is identical when labels, image paths and matching metadata are absent.
    for e in entries[:5] + entries[200:205]:
        assert np.array_equal(geom.corrected_prediction(e, frozen, form),
                              geom.corrected_prediction({"components": e["components"]}, frozen, form))
    checkpoints = ["compact_fullres/best.pt", "denoise_seed42/best.pt", "denoise_seed123/best.pt"]
    payload = {"frozen_at": now(), "selected": selected, "candidates": reports, "extraction": settings,
               "form": form, "final_form_cv": comparison, "regression": specification,
               "source_sha256": {name: hashlib.sha256((hw2.ROOT/name).read_bytes()).hexdigest() for name in SOURCES},
               "checkpoint_sha256": {name: hashlib.sha256((hw2.RESULTS/name).read_bytes()).hexdigest() for name in checkpoints},
               "prediction_label_independence_checked": True,
               "pixel_f1_goal": .96,
               "protocol": "5 outer folds / 3 inner folds; conditional on earlier data reuse. Neural weights trained on 800 real normal images only. Calibration regression learns from real Train weak masks inside each fitting fold. Candidate selection uses validation only. Test was already reported twice; repeat evaluation is not a new holdout."}
    hw2.write_json(OUT / "frozen_selection.json", payload)
    print(json.dumps({"selected": selected, "form": form, "extraction": settings}), flush=True)


def load_models(residual_name, device):
    names = (["compact_fullres", "denoise_seed42", "denoise_seed123"] if residual_name == "ensemble"
             else ["compact_fullres" if residual_name == "signed" else residual_name])
    models = {}
    for name in names:
        state = torch.load(hw2.RESULTS / name / "best.pt", map_location=device, weights_only=True)
        model = (hw2.build_model(hw2.Config(**state["config"])) if name == "compact_fullres"
                 else dae.DenoisingAutoencoder(state["settings"]["width"]))
        model.load_state_dict(state["state_dict"])
        models[name] = model.to(device).eval()
    return models


def predict_residual(residual, settings, regressor, form):
    score = v2.score_map(residual, settings["kind"], settings["window"], settings["border"])
    components = v2.extract_components(score, settings["threshold"])
    for c in components:
        c["curve_features"] = geom.curve_features(score, c)
    return geom.corrected_prediction({"components": components}, regressor, form)


@torch.inference_mode()
def evaluate():
    if (OUT / "test.json").exists():
        print("Completed Test exists; not rerunning", flush=True)
        return
    frozen = v2.read(OUT / "frozen_selection.json")
    for name, value in frozen["source_sha256"].items():
        assert hashlib.sha256((hw2.ROOT/name).read_bytes()).hexdigest() == value
    for name, value in frozen["checkpoint_sha256"].items():
        assert hashlib.sha256((hw2.RESULTS/name).read_bytes()).hexdigest() == value
    settings = frozen["extraction"]
    geom.MIN_AREA, geom.MIN_ELONGATION = settings["min_area"], settings["min_elongation"]
    hw2.seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(settings["residual_name"], device)
    regressor = FrozenRegressor(frozen["regression"])
    records = v2.read(hw2.RESULTS / "splits.json")["test"]
    pixel_counts, image_counts = np.zeros(4, np.int64), np.zeros(4, np.int64)
    per_image, examples = [], []
    chosen = [0] + [i for i, r in enumerate(records) if r["defective"]][:2]
    square = {name: 0. for name in models}
    absolute = {name: 0. for name in models}
    mean_square = mean_absolute = 0.
    for start in range(0, len(records), 4):
        images, truth = hw2.load_arrays(records[start:start+4], 512, masks=True)
        x = torch.from_numpy(images).to(device)
        residual = {name: (model(x)-x).squeeze(1).cpu().numpy() for name, model in models.items()}
        for name, value in residual.items():
            square[name] += float(np.square(value.astype(np.float64)).sum())
            absolute[name] += float(np.abs(value).sum(dtype=np.float64))
        mean = np.mean(np.stack(list(residual.values())), axis=0)
        mean_square += float(np.square(mean.astype(np.float64)).sum())
        mean_absolute += float(np.abs(mean).sum(dtype=np.float64))
        scores = (ensemble.combine(residual["compact_fullres"], residual["denoise_seed42"], residual["denoise_seed123"])
                  if settings["residual_name"] == "ensemble" else next(iter(residual.values())))
        for j in range(len(images)):
            i = start+j
            prediction = predict_residual(scores[j], settings, regressor, frozen["form"])
            counts = v2.direct_metrics(prediction, truth[j])
            pixel_counts += counts
            defective, predicted = records[i]["defective"], bool(prediction.any())
            category = 0 if defective and predicted else (1 if predicted else (2 if defective else 3))
            image_counts[category] += 1
            per_image.append({"image": records[i]["image"], "defective": defective, "counts": counts.tolist(), "image_category": category})
            if i in chosen:
                examples.append({"index": i, "image": images[j, 0], "score": scores[j], "truth": truth[j], "prediction": prediction})
        if start % 200 == 0:
            print(f"Frozen round-3 Test {min(start+4,len(records))}/{len(records)}", flush=True)
    count = len(records)*512*512
    rng = np.random.default_rng(42)
    bootstrap = []
    array = np.asarray([r["counts"] for r in per_image])
    for _ in range(1000):
        counts = array[rng.integers(len(records), size=len(records))].sum(axis=0)
        bootstrap.append(hw2.confusion_metrics(*counts)["f1"])
    result = {"evaluated_at": now(), "frozen_selection": frozen, "images": len(records),
              "pixel_metrics": hw2.confusion_metrics(*pixel_counts),
              "image_metrics_separate": hw2.confusion_metrics(*image_counts),
              "reconstruction_each_model": {name: {"mse": square[name]/count, "mae": absolute[name]/count} for name in models},
              "reconstruction_mean_output": {"mse": mean_square/count, "mae": mean_absolute/count},
              "pixel_bootstrap_95_interval": np.quantile(bootstrap, [.025,.975]).tolist(),
              "goal_achieved_pixel_f1_over_096": hw2.confusion_metrics(*pixel_counts)["f1"] > .96,
              "limitation": "Same official Test reused after two earlier reports. No round-3 Test tuning. Geometric regression uses Train weak masks; neural AE training uses real normal images only."}
    hw2.write_json(OUT / "test_per_image.json", per_image)
    hw2.write_json(OUT / "test.json", result)
    np.savez_compressed(OUT / "test_examples.npz", indices=[e["index"] for e in examples],
                        **{key: np.stack([e[key] for e in examples]) for key in ("image", "score", "truth", "prediction")})
    print(json.dumps({key: result[key] for key in ("pixel_metrics", "image_metrics_separate", "goal_achieved_pixel_f1_over_096")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "evaluate"])
    args = parser.parse_args()
    {"freeze": freeze, "evaluate": evaluate}[args.command]()

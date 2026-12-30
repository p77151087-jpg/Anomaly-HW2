"""Validation-only investigation of residual geometry; keeps pixel F1 unchanged."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.compose import TransformedTargetRegressor

import hw2
import optimize_hw2 as v2

OUT = hw2.RESULTS / "geometry_v3"
SEARCH_TREES = False
MIN_AREA = 30
MIN_ELONGATION = 2.


def region_moments(mask):
    points = np.argwhere(mask)
    center = points.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(points - center, rowvar=False))
    return center, np.sqrt(values) * 2, vectors


def prepare(residual_name="signed", threshold=.06, window=5):
    OUT.mkdir(parents=True, exist_ok=True)
    records, _, _ = v2.split_validation()
    residuals = np.load(v2.CACHE / f"{residual_name}.npy", mmap_mode="r")
    truth = np.load(v2.CACHE / "truth.npy", mmap_mode="r")
    entries = []
    settings = {"kind": "squared", "window": window, "border": 8, "threshold": threshold}
    for i, residual in enumerate(residuals):
        score = v2.score_map(residual, settings["kind"], settings["window"], settings["border"])
        components = v2.extract_components(score, settings["threshold"])
        entry = {"image": records[i]["image"], "defective": records[i]["defective"],
                 "components": [{k: value.tolist() if isinstance(value, np.ndarray) else value
                                 for k, value in c.items()} for c in components]}
        if records[i]["defective"]:
            center, axes, vectors = region_moments(truth[i])
            entry["label_geometry"] = {"center": center.tolist(), "axes": axes.tolist(), "vectors": vectors.tolist()}
            if components:
                match = min(range(len(components)), key=lambda j: np.linalg.norm(components[j]["center"] - center))
                entry["diagnostic_nearest_component"] = match
        entries.append(entry)
    hw2.write_json(OUT / "validation_components.json", entries)
    hw2.write_json(OUT / "extraction.json", {"residual_name": residual_name, **settings,
                    "min_area": MIN_AREA, "min_elongation": MIN_ELONGATION})
    matched = [e for e in entries if "diagnostic_nearest_component" in e]
    rows = []
    for e in matched:
        c = e["components"][e["diagnostic_nearest_component"]]
        target = e["label_geometry"]
        rows.append([*c["axes"], *target["axes"], np.linalg.norm(np.array(c["center"]) - target["center"]), c["area"], c["elongation"]])
    array = np.asarray(rows)
    for name, values in (("component_short_long", array[:, :2]), ("label_short_long", array[:, 2:4]),
                         ("long_ratio", array[:, 3] / np.maximum(array[:, 1], .1)),
                         ("label_short_over_component_long", array[:, 2] / np.maximum(array[:, 1], .1)),
                         ("center_distance", array[:, 4])):
        print(name, np.quantile(values, [.1, .25, .5, .75, .9], axis=0).tolist(), flush=True)
    print("Matched:", len(matched), flush=True)


def features(component, form):
    short, long = component["axes"]
    if form == "linear":
        return [short, long]
    if form == "shape":
        return [short, long, np.sqrt(component["area"]), component["area"] / max(long, 1)]
    if form == "curvature":
        return [short, long, *component["curve_features"][:6]]
    if form in ("pose", "forest"):
        return [short, long, short**2, long**2, short*long, *component["curve_features"]]
    return [short, long, short**2, long**2, short*long, np.sqrt(component["area"])]


def fit_calibration(entries, indices, form):
    x, y = [], []
    for i in indices:
        e = entries[i]
        if "diagnostic_nearest_component" not in e:
            continue
        component = e["components"][e["diagnostic_nearest_component"]]
        # Matching is used for fitting on training-fold labels only.
        if np.linalg.norm(np.array(component["center"]) - e["label_geometry"]["center"]) > 10:
            continue
        x.append(features(component, form))
        target = list(e["label_geometry"]["axes"])
        if form == "pose":
            vectors = np.asarray(component["vectors"])
            shift = (np.array(e["label_geometry"]["center"]) - component["center"]) @ vectors
            direction = np.asarray(e["label_geometry"]["vectors"])[:, 1] @ vectors
            if direction[1] < 0:
                direction *= -1
            target += shift.tolist() + [float(np.arctan2(direction[0], direction[1]))]
        y.append(target)
    model = (TransformedTargetRegressor(
        regressor=ExtraTreesRegressor(n_estimators=128, max_depth=6, min_samples_leaf=4, random_state=42, n_jobs=2),
        transformer=StandardScaler()) if form == "forest" else make_pipeline(StandardScaler(), Ridge(alpha=10.)))
    model.fit(x, y)
    return model


def corrected_prediction(entry, model, form):
    components = []
    for c in entry["components"]:
        if c["area"] < MIN_AREA or c["elongation"] < MIN_ELONGATION:
            continue
        current = {k: np.asarray(v) if k in ("axes", "center", "vectors") else v for k, v in c.items()}
        output = model.predict([features(c, form)])[0]
        axes = output[:2]
        current["axes"] = np.clip(axes, [2, 4], [50, 120])
        if form == "pose":
            current["center"] = current["center"] + np.clip(output[2:4], -8, 8) @ current["vectors"].T
            angle = np.clip(output[4], -.35, .35)
            rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
            current["vectors"] = current["vectors"] @ rotation
        components.append(current)
    return v2.ellipse_prediction(components, MIN_AREA, 0, 0, MIN_ELONGATION)


def cross_validate():
    entries = v2.read(OUT / "validation_components.json")
    truth = np.load(v2.CACHE / "truth.npy", mmap_mode="r")
    labels = [e["defective"] for e in entries]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=20261006).split(np.arange(len(entries)), labels))
    results = []
    for form in ("linear", "shape", "quadratic"):
        counts = np.zeros(4, np.int64)
        fold_metrics, training_metrics, per_image = [], [], []
        for fold, (training, validation) in enumerate(folds):
            model = fit_calibration(entries, training, form)
            metrics = {}
            for subset, indices in (("training", training), ("validation", validation)):
                c = np.zeros(4, np.int64)
                for i in indices:
                    predicted = corrected_prediction(entries[i], model, form)
                    measured = v2.direct_metrics(predicted, truth[i])
                    c += measured
                    if subset == "validation":
                        per_image.append({"index": int(i), "fold": fold, "counts": measured.tolist()})
                metrics[subset] = hw2.confusion_metrics(*c)
            counts += np.array([metrics["validation"][k] for k in ("tp", "fp", "fn", "tn")])
            fold_metrics.append(metrics["validation"])
            training_metrics.append(metrics["training"])
            print(json.dumps({"form": form, "fold": fold, "train_f1": metrics["training"]["f1"],
                              "held_out_f1": metrics["validation"]["f1"]}), flush=True)
        result = {"form": form, "out_of_fold": hw2.confusion_metrics(*counts), "folds": fold_metrics,
                  "training_folds": training_metrics, "per_image": per_image}
        results.append(result)
        hw2.write_json(OUT / "cross_validation.json", results)
    hw2.write_json(OUT / "protocol.json", {"fold_seed": 20261006, "folds": 5, "ridge_alpha": 10.,
                    "forms": ["linear", "shape", "quadratic"],
                    "disclosure": "AE remains normal-only; geometric regression uses real Train defect labels inside each fitting fold. This is supervised postprocessing, not fully unsupervised anomaly segmentation.",
                    "caveat": "Validation data influenced earlier rounds. Cross-validation estimates new calibration generalization conditionally; it cannot erase prior reuse."})


def metric_on(entries, truth, indices, model, form):
    counts = np.zeros(4, np.int64)
    for i in indices:
        counts += v2.direct_metrics(corrected_prediction(entries[i], model, form), truth[i])
    return counts


def nested_cv():
    entries = v2.read(OUT / "validation_components.json")
    truth = np.load(v2.CACHE / "truth.npy", mmap_mode="r")
    labels = np.array([e["defective"] for e in entries])
    outer = StratifiedKFold(5, shuffle=True, random_state=20261006)
    reports, total = [], np.zeros(4, np.int64)
    for fold, (fitting, held_out) in enumerate(outer.split(np.arange(len(entries)), labels)):
        inner = list(StratifiedKFold(3, shuffle=True, random_state=7700+fold).split(fitting, labels[fitting]))
        candidates = []
        first = next(c for e in entries for c in e["components"])
        forms = ("linear", "quadratic", "curvature") if "curve_features" in first else ("linear", "shape", "quadratic")
        if len(first.get("curve_features", [])) == 10:
            forms += ("pose",)
        if SEARCH_TREES:
            forms += ("forest",)
        for form in forms:
            counts = np.zeros(4, np.int64)
            for a, b in inner:
                model = fit_calibration(entries, fitting[a], form)
                counts += metric_on(entries, truth, fitting[b], model, form)
            candidates.append({"form": form, **hw2.confusion_metrics(*counts)})
        form = max(candidates, key=lambda row: row["f1"])["form"]
        model = fit_calibration(entries, fitting, form)
        test_counts = metric_on(entries, truth, held_out, model, form)
        train_counts = metric_on(entries, truth, fitting, model, form)
        total += test_counts
        row = {"fold": fold, "selected_form": form, "inner_candidates": candidates,
               "fit_metrics": hw2.confusion_metrics(*train_counts), "held_out_metrics": hw2.confusion_metrics(*test_counts),
               "fitting_images": [entries[i]["image"] for i in fitting],
               "held_out_images": [entries[i]["image"] for i in held_out]}
        reports.append(row)
        hw2.write_json(OUT / "nested_cv.json", {"folds": reports, "out_of_fold": hw2.confusion_metrics(*total)})
        print(json.dumps({"outer_fold": fold, "chosen": form, "train_f1": row["fit_metrics"]["f1"],
                          "held_out_f1": row["held_out_metrics"]["f1"]}), flush=True)


def curve_features(score, component):
    center, vectors = np.asarray(component["center"]), np.asarray(component["vectors"])
    short, long = component["axes"]
    radius = int(np.ceil(max(short, long))) + 5
    lo, hi = np.maximum(np.floor(center).astype(int)-radius, 0), np.minimum(np.ceil(center).astype(int)+radius+1, 512)
    yy, xx = np.mgrid[lo[0]:hi[0], lo[1]:hi[1]]
    projected = np.stack((yy-center[0], xx-center[1]), -1) @ vectors
    v, u = projected[..., 0], projected[..., 1]
    weight = np.maximum(score[lo[0]:hi[0], lo[1]:hi[1]] - .015, 0)**2
    weight *= (np.abs(v) < short+3) & (np.abs(u) < long)
    centres, positions, width = [], [], []
    for position in np.linspace(-.9, .9, 15):
        chosen = np.abs(u/max(long, 1)-position) < .075
        w = weight*chosen
        mass = w.sum()
        if mass > 1e-9:
            vc = (v*w).sum()/mass
            centres.append(vc)
            positions.append(position)
            width.append(np.sqrt(((v-vc)**2*w).sum()/mass))
    if len(positions) < 5:
        return [0.] * 10
    polynomial = np.polynomial.polynomial.polyfit(positions, centres, 3)
    values = np.polynomial.polynomial.polyval(np.linspace(-1, 1, 40), polynomial)
    fitted = np.polynomial.polynomial.polyval(positions, polynomial)
    return [abs(float(polynomial[2])), abs(float(polynomial[3])), float(np.ptp(values)),
            float(np.mean(width)), float(np.mean((fitted-centres)**2)), float(np.sqrt(weight.max())),
            *polynomial.tolist()]


def enrich():
    entries = v2.read(OUT / "validation_components.json")
    settings = v2.read(OUT / "extraction.json") if (OUT / "extraction.json").exists() else {
        "residual_name": "signed", "kind": "squared", "window": 5, "border": 8, "threshold": .06}
    residuals = np.load(v2.CACHE / f"{settings['residual_name']}.npy", mmap_mode="r")
    for i, entry in enumerate(entries):
        score = v2.score_map(residuals[i], settings["kind"], settings["window"], settings["border"])
        for component in entry["components"]:
            component["curve_features"] = curve_features(score, component)
    hw2.write_json(OUT / "validation_components.json", entries)
    print("Residual curvature features added without reading labels", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "cv", "nested", "enrich", "validate"])
    parser.add_argument("--residual", default="signed")
    parser.add_argument("--threshold", type=float, default=.06)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--output", default="geometry_v3")
    parser.add_argument("--trees", action="store_true")
    parser.add_argument("--min-area", type=int, default=30)
    parser.add_argument("--min-elongation", type=float, default=2.)
    args = parser.parse_args()
    OUT = hw2.RESULTS / args.output
    SEARCH_TREES = args.trees
    MIN_AREA, MIN_ELONGATION = args.min_area, args.min_elongation
    {"prepare": lambda: prepare(args.residual, args.threshold, args.window), "cv": cross_validate,
     "nested": nested_cv, "enrich": enrich,
     "validate": lambda: (prepare(args.residual, args.threshold, args.window), enrich(), nested_cv())}[args.command]()

"""Second-round Class8 optimization; all choices use official Train validation.

Round 1 Test was already reported. Round 2 must therefore be described as a
repeated benchmark evaluation, not a new untouched holdout experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from datetime import datetime, timezone, timedelta

import numpy as np
from scipy import ndimage as ndi
import torch

import hw2

ROOT = hw2.ROOT
OUT = ROOT / "results" / "optimization_v2"
CACHE = ROOT / ".cache" / "optimization_v2"
MODEL = "compact_fullres"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def split_validation():
    splits = read(hw2.RESULTS / "splits.json")
    records = splits["validation_normal"] + splits["validation_defective"]
    rng = np.random.default_rng(20261005)
    normal, defective = rng.permutation(200), rng.permutation(150) + 200
    tune = np.sort(np.r_[normal[:100], defective[:75]])
    confirm = np.sort(np.r_[normal[100:], defective[75:]])
    assert set(tune).isdisjoint(confirm) and len(tune) + len(confirm) == len(records)
    return records, tune, confirm


def prepare():
    hw2.seed_everything()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    records, tune, confirm = split_validation()
    protocol = {
        "dataset": "DAGM Class8 only", "model": MODEL,
        "training": "original 800 normal Train images; original checkpoint unchanged",
        "tuning_images": [records[i]["image"] for i in tune],
        "confirmation_images": [records[i]["image"] for i in confirm],
        "split_seed": 20261005,
        "selection": "175 tuning images (100 normal + 75 defective), then confirmation on other 175",
        "caveat": "Both validation subsets were used in round 1. Confirmation is a stability check, not a fresh holdout. Official Test was evaluated in round 1; round 2 choices use Train validation only.",
        "checkpoint_sha256": hashlib.sha256((hw2.RESULTS / MODEL / "best.pt").read_bytes()).hexdigest(),
    }
    previous_protocol = read(OUT / "protocol.json") if (OUT / "protocol.json").exists() else {}
    compatible = all(previous_protocol.get(k) == protocol[k] for k in
                     ("checkpoint_sha256", "tuning_images", "confirmation_images"))
    if compatible and all((CACHE / f"{name}.npy").exists() for name in ("images", "truth", "signed")):
        try:
            compatible = all(np.load(CACHE / f"{name}.npy", mmap_mode="r").shape == (350, 512, 512)
                             for name in ("images", "truth", "signed"))
        except (ValueError, OSError):
            compatible = False
        if compatible:
            print("Existing validation residual cache verified", flush=True)
            return
    hw2.write_json(OUT / "protocol.json", protocol)
    images, truth = hw2.load_arrays(records, 512, masks=True)
    np.save(CACHE / "truth.npy", truth)
    np.save(CACHE / "images.npy", images[:, 0])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = read(hw2.RESULTS / MODEL / "result.json")
    model = hw2.build_model(hw2.Config(**result["config"])).to(device)
    checkpoint = torch.load(hw2.RESULTS / MODEL / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    signed = np.empty_like(images[:, 0])
    offset = 0
    with torch.inference_mode():
        for (x,) in hw2.data_loader(images, 4):
            x = x.to(device)
            signed[offset:offset + len(x)] = (model(x) - x).squeeze(1).cpu().numpy()
            offset += len(x)
    np.save(CACHE / "signed.npy", signed)
    print(f"Prepared {len(records)} validation residuals; Test not loaded", flush=True)


def score_map(residual, kind, window, border=0):
    if kind == "absolute":
        base = np.abs(residual)
    elif kind == "positive":
        base = np.maximum(residual, 0)
    elif kind == "negative":
        base = np.maximum(-residual, 0)
    elif kind in ("signed", "signed_absolute"):
        base = residual
    elif kind == "squared":
        base = residual ** 2
    else:
        raise ValueError(kind)
    score = ndi.uniform_filter(base, size=window, mode="mirror") if window > 1 else base.copy()
    if kind == "signed_absolute":
        score = np.abs(score)
    elif kind == "squared":
        score = np.sqrt(np.maximum(score, 0))
    score = np.maximum(score, 0)
    if border:
        score[:border] = score[-border:] = 0
        score[:, :border] = score[:, -border:] = 0
    return score


def histogram_metrics(positive, negative):
    tp = np.cumsum(positive[::-1])[::-1]
    fp = np.cumsum(negative[::-1])[::-1]
    fn = positive.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    index = int(np.argmax(f1))
    return index, hw2.confusion_metrics(tp[index], fp[index], fn[index], negative.sum() - fp[index])


def search_scores():
    prepare()
    _, tune, confirm = split_validation()
    residuals = np.load(CACHE / "signed.npy", mmap_mode="r")
    truth = np.load(CACHE / "truth.npy", mmap_mode="r")
    candidates = []
    bins = 16384  # Threshold grid 1 / 16384, same >= semantics as direct evaluation.
    tune_set = set(tune)
    for kind in ("absolute", "positive", "negative", "signed", "signed_absolute", "squared"):
        for window in (9, 17, 25, 33, 49):
            for border in (0, 8):
                pos = np.zeros((2, bins), dtype=np.int64)
                neg = np.zeros((2, bins), dtype=np.int64)
                for i in range(len(residuals)):
                    score = score_map(residuals[i], kind, window, border)
                    quant = np.clip((score * bins).astype(np.int32), 0, bins - 1)
                    subset = 0 if i in tune_set else 1
                    pos[subset] += np.bincount(quant[truth[i]], minlength=bins)
                    neg[subset] += np.bincount(quant[~truth[i]], minlength=bins)
                idx, tuning = histogram_metrics(pos[0], neg[0])
                tp, fp = pos[1, idx:].sum(), neg[1, idx:].sum()
                confirmation = hw2.confusion_metrics(tp, fp, pos[1, :idx].sum(), neg[1, :idx].sum())
                row = {"kind": kind, "window": window, "border": border, "threshold": idx / bins,
                       "tuning": tuning, "confirmation": confirmation}
                candidates.append(row)
                hw2.write_json(OUT / "score_search.json", candidates)
                print(json.dumps({k: row[k] for k in ("kind", "window", "border", "threshold")}
                                 | {"tuning_f1": tuning["f1"], "confirmation_f1": confirmation["f1"]}), flush=True)
    selected = max(candidates, key=lambda r: r["tuning"]["f1"])
    hw2.write_json(OUT / "score_selected.json", selected)


def inspect_validation():
    prepare()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    images = np.load(CACHE / "images.npy", mmap_mode="r")
    signed = np.load(CACHE / "signed.npy", mmap_mode="r")
    truth = np.load(CACHE / "truth.npy", mmap_mode="r")
    records, _, _ = split_validation()
    indices = [0, 1, 200, 201, 202, 203]
    fig, axes = plt.subplots(len(indices), 4, figsize=(12, 16))
    for row, i in enumerate(indices):
        axes[row, 0].imshow(images[i], cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_title(Path(records[i]["image"]).name)
        axes[row, 1].imshow(signed[i], cmap="coolwarm", vmin=-.15, vmax=.15)
        axes[row, 2].imshow(score_map(signed[i], "signed", 25), cmap="magma", vmin=0, vmax=.05)
        axes[row, 3].imshow(truth[i], cmap="gray")
        for ax in axes[row]:
            ax.axis("off")
    for ax, title in zip(axes[0], ("Validation image", "Reconstruction - image", "Signed mean (25)", "Weak mask")):
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(OUT / "validation_diagnostics.png", dpi=140)
    plt.close(fig)


def extract_components(score, threshold, min_area=12, closing=3):
    seeds = score >= threshold
    # Closing joins short gaps within a crack without expanding all predictions.
    if closing > 1:
        seeds = ndi.binary_closing(seeds, structure=np.ones((closing, closing), dtype=bool))
    labels, count = ndi.label(seeds, structure=np.ones((3, 3), dtype=bool))
    objects = ndi.find_objects(labels)
    components = []
    for label_id, box in enumerate(objects, 1):
        if box is None:
            continue
        coordinates = np.argwhere(labels[box] == label_id)
        if len(coordinates) < min_area:
            continue
        coordinates += np.array([box[0].start, box[1].start])
        center = coordinates.mean(axis=0)
        cov = np.cov(coordinates - center, rowvar=False)
        values, vectors = np.linalg.eigh(cov)
        projected = (coordinates - center) @ vectors
        lo, hi = projected.min(axis=0), projected.max(axis=0)
        center = center + ((lo + hi) / 2) @ vectors.T
        axes = (hi - lo) / 2
        components.append({"center": center, "vectors": vectors, "axes": axes,
                           "area": len(coordinates), "elongation": float(np.sqrt((values[1] + 1) / (values[0] + 1)))})
    return components


def ellipse_prediction(components, min_area, padding_minor, padding_major, min_elongation=1):
    prediction = np.zeros((512, 512), dtype=bool)
    for component in components:
        if component["area"] < min_area or component["elongation"] < min_elongation:
            continue
        center, vectors = component["center"], component["vectors"]
        axes = component["axes"] + np.array([padding_minor, padding_major])
        axes = np.maximum(axes, 1)
        radius = int(np.ceil(max(axes))) + 1
        lower = np.maximum(np.floor(center).astype(int) - radius, 0)
        upper = np.minimum(np.ceil(center).astype(int) + radius + 1, 512)
        yy, xx = np.mgrid[lower[0]:upper[0], lower[1]:upper[1]]
        positions = np.stack((yy - center[0], xx - center[1]), axis=-1)
        projected = positions @ vectors
        ellipse = np.sum((projected / axes) ** 2, axis=-1) <= 1
        prediction[lower[0]:upper[0], lower[1]:upper[1]] |= ellipse
    return prediction


def direct_metrics(prediction, truth):
    tp = np.count_nonzero(prediction & truth)
    fp = np.count_nonzero(prediction & ~truth)
    fn = np.count_nonzero(~prediction & truth)
    return np.array([tp, fp, fn, truth.size - tp - fp - fn], dtype=np.int64)


def search_regions(refine=False):
    """Fit a coarse ellipse to AE residual components, matching weak-label geometry.

    No labels are consumed by extract_components or ellipse_prediction. They are
    used only to measure the validation performance of global configurations.
    """
    prepare()
    _, tune, confirm = split_validation()
    tune_set = set(tune)
    residuals = np.load(CACHE / "signed.npy", mmap_mode="r")
    truth = np.load(CACHE / "truth.npy", mmap_mode="r")
    all_results = []
    if refine:
        base = read(OUT / "region_selected.json")
        variants = [(area, minor, major, elongation)
                    for area in (12, 30) for minor in (8, 12, 16)
                    for major in (8, 16) for elongation in (1, 2)]
        kinds, windows, thresholds = (base["kind"],), (base["window"],), (0.06, 0.07, 0.09)
    else:
        variants = [(area, minor, major, 1)
                    for area in (12, 30) for minor in (4, 8) for major in (4, 8)]
        kinds, windows, thresholds = ("absolute", "squared"), (3, 5), (0.07, 0.09, 0.12)
    prefix = "region_refine" if refine else "region"
    for kind in kinds:
        for window in windows:
            for threshold in thresholds:
                counts = np.zeros((len(variants), 2, 4), dtype=np.int64)
                for i, residual in enumerate(residuals):
                    score = score_map(residual, kind, window, border=8)
                    components = extract_components(score, threshold)
                    subset = 0 if i in tune_set else 1
                    if not components:
                        positives = np.count_nonzero(truth[i])
                        counts[:, subset] += np.array([0, 0, positives, truth[i].size - positives])
                        continue
                    for j, (area, minor, major, elongation) in enumerate(variants):
                        prediction = ellipse_prediction(components, area, minor, major, elongation)
                        counts[j, subset] += direct_metrics(prediction, truth[i])
                    if i % 100 == 0:
                        print(f"Region search {kind}/{window}/{threshold}: {i + 1}/{len(residuals)}", flush=True)
                for variant, count in zip(variants, counts):
                    area, minor, major, elongation = variant
                    all_results.append({"kind": kind, "window": window, "border": 8, "threshold": threshold,
                                        "min_area": area, "padding_minor": minor, "padding_major": major,
                                        "min_elongation": elongation, "closing": 3,
                                        "tuning": hw2.confusion_metrics(*count[0]),
                                        "confirmation": hw2.confusion_metrics(*count[1])})
                hw2.write_json(OUT / f"{prefix}_search.json", all_results)
                selected = max(all_results[-len(variants):], key=lambda r: r["tuning"]["f1"])
                print(json.dumps({"region_candidate": selected}), flush=True)
    selected = max(all_results, key=lambda r: r["tuning"]["f1"])
    hw2.write_json(OUT / f"{prefix}_selected.json", selected)


def predict(residual, settings):
    score = score_map(residual, settings["kind"], settings["window"], settings["border"])
    if settings.get("method") == "ellipse" or "min_area" in settings:
        components = extract_components(score, settings["threshold"], closing=settings["closing"])
        return ellipse_prediction(components, settings["min_area"], settings["padding_minor"],
                                  settings["padding_major"], settings["min_elongation"])
    return score >= settings["threshold"]


def freeze():
    if (OUT / "test.json").exists():
        print("Completed Test exists; retaining its original frozen selection", flush=True)
        return
    candidates = []
    for filename, method in (("score_selected.json", "threshold"), ("region_selected.json", "ellipse"),
                             ("region_refine_selected.json", "ellipse")):
        row = read(OUT / filename)
        candidates.append({"source": filename, "method": method, **row})
    selected = max(candidates, key=lambda r: r["tuning"]["f1"])
    payload = {"selected": selected, "candidates": candidates, "model": MODEL,
               "criterion": "highest tuning pixel F1; confirmation not used for ranking",
               "frozen_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
               "optimizer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "hw2_sha256": hashlib.sha256((ROOT / "hw2.py").read_bytes()).hexdigest(),
               "checkpoint_sha256": read(OUT / "protocol.json")["checkpoint_sha256"],
               "protocol": read(OUT / "protocol.json")}
    hw2.write_json(OUT / "frozen_selection.json", payload)
    print(json.dumps({"frozen": selected}), flush=True)


def evaluate():
    frozen = read(OUT / "frozen_selection.json")
    if (OUT / "test.json").exists():
        print("Completed round-2 Test result already exists; not rerunning", flush=True)
        return
    assert frozen["optimizer_sha256"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert frozen["hw2_sha256"] == hashlib.sha256((ROOT / "hw2.py").read_bytes()).hexdigest()
    assert frozen["checkpoint_sha256"] == hashlib.sha256((hw2.RESULTS / MODEL / "best.pt").read_bytes()).hexdigest()
    hw2.seed_everything()
    settings = frozen["selected"]
    result = read(hw2.RESULTS / MODEL / "result.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = hw2.build_model(hw2.Config(**result["config"])).to(device)
    checkpoint = torch.load(hw2.RESULTS / MODEL / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    records = read(hw2.RESULTS / "splits.json")["test"]
    per_image, counts, previous_counts = [], np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64)
    image_counts = np.zeros(4, dtype=np.int64)
    square_error = absolute_error = 0.0
    old = result["calibration"]["selected"]
    old_settings = {"kind": "absolute", "window": old["smoothing"], "border": 0, "threshold": old["threshold"]}
    examples, chosen = [], [0] + [i for i, r in enumerate(records) if r["defective"]][:2]
    with torch.inference_mode():
        for start in range(0, len(records), 4):
            images, truth = hw2.load_arrays(records[start:start + 4], 512, masks=True)
            x = torch.from_numpy(images).to(device)
            residuals = (model(x) - x).squeeze(1).cpu().numpy()
            square_error += float(np.sum(residuals.astype(np.float64) ** 2))
            absolute_error += float(np.sum(np.abs(residuals), dtype=np.float64))
            for offset, residual in enumerate(residuals):
                i = start + offset
                prediction = predict(residual, settings)
                previous = predict(residual, old_settings)
                count = direct_metrics(prediction, truth[offset])
                old_count = direct_metrics(previous, truth[offset])
                counts += count
                previous_counts += old_count
                is_defective, predicted_defective = records[i]["defective"], bool(prediction.any())
                class_index = 0 if is_defective and predicted_defective else (1 if predicted_defective else (2 if is_defective else 3))
                image_counts[class_index] += 1
                per_image.append({"image": records[i]["image"], "defective": is_defective,
                                  "counts": count.tolist(), "previous_counts": old_count.tolist()})
                if i in chosen:
                    examples.append({"index": i, "image": images[offset, 0], "residual": residual,
                                     "truth": truth[offset], "prediction": prediction, "previous": previous})
            if start % 100 == 0:
                print(f"Test inference {min(start + 4, len(records))}/{len(records)}", flush=True)
    pixels = len(records) * 512 * 512
    previous_measured = read(hw2.RESULTS / MODEL / "test.json")["pixel_metrics"]
    assert max(abs(int(previous_counts[j]) - previous_measured[k]) for j, k in enumerate(("tp", "fp", "fn", "tn"))) <= 4
    bootstrap = []
    rng = np.random.default_rng(42)
    all_counts = np.array([r["counts"] for r in per_image])
    for _ in range(1000):
        sampled = all_counts[rng.integers(len(records), size=len(records))].sum(axis=0)
        bootstrap.append(hw2.confusion_metrics(*sampled)["f1"])
    evaluation = {"experiment": "compact_fullres_optimized_regions", "model": MODEL,
                  "evaluated_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  "selection_frozen_before_test": frozen,
                  "images": len(records), "normal_images": 1000, "defective_images": 150,
                  "input_size": [512, 512], "evaluation_mask_size": [512, 512],
                  "reconstruction": {"mse": square_error / pixels, "mae": absolute_error / pixels},
                  "pixel_metrics": hw2.confusion_metrics(*counts),
                  "previous_pixel_metrics_reproduced": hw2.confusion_metrics(*previous_counts),
                  "image_classification_metrics_separate": hw2.confusion_metrics(*image_counts),
                  "pixel_f1_bootstrap_95_interval": np.quantile(bootstrap, [.025, .975]).tolist(),
                  "bootstrap_description": "1000 image-level resamples; fixed model, excludes tuning/retraining uncertainty",
                  "limitation": "Repeat evaluation on the same official Test used in round 1. No Test labels used for round-2 parameter search; not a fresh untouched holdout."}
    hw2.write_json(OUT / "test_per_image.json", per_image)
    hw2.write_json(OUT / "test.json", evaluation)
    np.savez_compressed(OUT / "test_examples.npz", indices=[e["index"] for e in examples],
                        **{key: np.stack([e[key] for e in examples]) for key in ("image", "residual", "truth", "prediction", "previous")})
    print(json.dumps({k: evaluation[k] for k in ("experiment", "reconstruction", "pixel_metrics", "pixel_f1_bootstrap_95_interval")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "search", "inspect", "regions", "refine", "freeze", "evaluate"])
    args = parser.parse_args()
    {"prepare": prepare, "search": search_scores, "inspect": inspect_validation,
     "regions": search_regions, "refine": lambda: search_regions(True),
     "freeze": freeze, "evaluate": evaluate}[args.command]()

"""Reproducible DAGM Class8 autoencoder experiments for AD Homework 2.

The sample-style architecture is adapted from the course sample and
https://github.com/msminhas93/anomaly-detection-using-autoencoders (MIT).
Training, splitting, calibration and evaluation are implemented here explicitly.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SEED = 42
BINS = 4096


@dataclass
class Config:
    name: str
    architecture: str = "compact"
    width: int = 16
    depth: int = 4
    activation: str = "leaky_relu"
    loss: str = "mse"
    learning_rate: float = 0.001
    batch_size: int = 16
    epochs: int = 20
    image_size: int = 128
    bounded_output: bool = False


CONFIGS = [
    Config("sample_baseline", architecture="sample", width=48, batch_size=8, epochs=10),
    Config("compact_mse"),
    Config("compact_lower_lr", learning_rate=0.0003),
    Config("compact_wider", width=32),
    Config("compact_l1", loss="l1"),
    Config("compact_relu", activation="relu"),
    Config("compact_shallower", depth=3),
    Config("compact_fullres", image_size=512, batch_size=4),
    Config("sample_fullres", architecture="sample", width=16, image_size=512, batch_size=4, epochs=30),
    Config("sample_fullres_sigmoid", architecture="sample", width=16, image_size=512,
           batch_size=4, epochs=30, bounded_output=True),
]


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False


def activation(name: str) -> nn.Module:
    return nn.ReLU() if name == "relu" else nn.LeakyReLU(0.2)


class SampleAutoencoder(nn.Module):
    """Course sample architecture, preserving its BatchNorm output and skips."""

    def __init__(self, width: int = 48, bounded_output: bool = False):
        super().__init__()
        self.encoders = nn.ModuleList()
        for index, kernel in enumerate((11, 9, 7, 5, 3)):
            self.encoders.append(nn.Sequential(
                nn.Conv2d(1 if index == 0 else width, width, kernel,
                          stride=1 if index == 0 else 2, padding=kernel // 2),
                nn.BatchNorm2d(width), nn.LeakyReLU(0.2)))
        self.decoders = nn.ModuleList()
        for index, kernel in enumerate((5, 7, 9, 11)):
            self.decoders.append(nn.Sequential(
                nn.ConvTranspose2d(width if index == 0 else 2 * width, width,
                                   kernel, 2, kernel // 2, output_padding=1),
                nn.BatchNorm2d(width), nn.LeakyReLU(0.2)))
        self.output = (nn.Sequential(nn.Conv2d(2 * width, 1, 1), nn.Sigmoid()) if bounded_output
                       else nn.Sequential(nn.Conv2d(2 * width, 1, 1),
                                          nn.BatchNorm2d(1), nn.LeakyReLU(0.2)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = []
        for block in self.encoders:
            x = block(x)
            features.append(x)
        for index, block in enumerate(self.decoders):
            if index:
                x = torch.cat((x, features[-1 - index]), dim=1)
            x = block(x)
        return self.output(torch.cat((x, features[0]), dim=1))


class CompactAutoencoder(nn.Module):
    """A bottleneck autoencoder with no input-to-output skip connections."""

    def __init__(self, width: int, depth: int, activation_name: str):
        super().__init__()
        channels = [width * min(2 ** index, 8) for index in range(depth)]
        encoders, decoders = [], []
        previous = 1
        for current in channels:
            encoders.extend((nn.Conv2d(previous, current, 3, 2, 1),
                             activation(activation_name),
                             nn.Conv2d(current, current, 3, 1, 1),
                             activation(activation_name)))
            previous = current
        for current in reversed(channels[:-1]):
            decoders.extend((nn.ConvTranspose2d(previous, current, 4, 2, 1),
                             activation(activation_name),
                             nn.Conv2d(current, current, 3, 1, 1),
                             activation(activation_name)))
            previous = current
        decoders.extend((nn.ConvTranspose2d(previous, width, 4, 2, 1),
                         activation(activation_name), nn.Conv2d(width, 1, 3, 1, 1),
                         nn.Sigmoid()))
        self.encoder, self.decoder = nn.Sequential(*encoders), nn.Sequential(*decoders)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def build_model(config: Config) -> nn.Module:
    if config.architecture == "sample":
        return SampleAutoencoder(config.width, config.bounded_output)
    return CompactAutoencoder(config.width, config.depth, config.activation)


def discover_records(split: str) -> list[dict]:
    folder = ROOT / "data" / "Class8" / split
    masks = {path.name.split("_")[0]: path for path in (folder / "Label").glob("*.PNG")}
    records = []
    for image in sorted(folder.glob("*.PNG")):
        mask = masks.get(image.stem)
        records.append({"image": image.relative_to(ROOT).as_posix(),
                        "mask": mask.relative_to(ROOT).as_posix() if mask else None,
                        "defective": mask is not None})
    if len(records) != 1150 or sum(record["defective"] for record in records) != 150:
        raise ValueError(f"Unexpected {split} data inventory; verify Labels.txt: {len(records)} images")
    metadata = folder / "Label" / "Labels.txt"
    if metadata.exists():
        lines = metadata.read_text(encoding="utf-8-sig").splitlines()
        stated = {}
        for line in lines:
            fields = line.split()
            if len(fields) >= 5 and fields[0].isdigit():
                stated[fields[2]] = int(fields[1])
        if len(stated) != len(records):
            raise ValueError("Metadata/image count mismatch")
        for record in records:
            if stated[Path(record["image"]).name] != int(record["defective"]):
                raise ValueError(f"Metadata/mask mismatch: {record['image']}")
    return records


def create_splits() -> dict:
    train = discover_records("Train")
    normal = [record for record in train if not record["defective"]]
    defective = [record for record in train if record["defective"]]
    order = np.random.default_rng(SEED).permutation(len(normal))
    training = [normal[index] for index in order[:800]]
    validation_normal = [normal[index] for index in order[800:]]
    splits = {"seed": SEED, "train_normal": training,
              "validation_normal": validation_normal,
              "validation_defective": defective,
              "test": discover_records("Test")}
    train_ids = {record["image"] for record in training}
    validation_ids = {record["image"] for record in validation_normal + defective}
    test_ids = {record["image"] for record in splits["test"]}
    assert train_ids.isdisjoint(validation_ids | test_ids)
    assert validation_ids.isdisjoint(test_ids)
    assert all(not record["defective"] for record in training)
    write_json(RESULTS / "splits.json", splits)
    return splits


def load_arrays(records: list[dict], image_size: int, masks: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    images = np.empty((len(records), 1, image_size, image_size), dtype=np.float32)
    truth = np.zeros((len(records), 512, 512), dtype=bool) if masks else None
    for index, record in enumerate(records):
        with Image.open(ROOT / record["image"]) as image:
            if image.size != (512, 512):
                raise ValueError(f"Unexpected image size: {image.size}")
            images[index, 0] = np.asarray(image.convert("L").resize(
                (image_size, image_size), Image.Resampling.BILINEAR), dtype=np.float32) / 255
        if truth is not None and record["mask"]:
            with Image.open(ROOT / record["mask"]) as mask:
                truth[index] = np.asarray(mask.convert("L")) > 0
    return images, truth


def data_loader(images: np.ndarray, batch_size: int, shuffle: bool = False) -> DataLoader:
    return DataLoader(TensorDataset(torch.from_numpy(images)), batch_size=batch_size,
                      shuffle=shuffle, num_workers=0, pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(SEED))


@torch.inference_mode()
def reconstruction_metrics(model: nn.Module, images: np.ndarray, device: torch.device) -> dict:
    model.eval()
    square_error = absolute_error = pixel_count = 0
    for (x,) in data_loader(images, 4 if images.shape[-1] >= 256 else 16):
        x = x.to(device)
        prediction = model(x)
        square_error += float(F.mse_loss(prediction, x, reduction="sum"))
        absolute_error += float(F.l1_loss(prediction, x, reduction="sum"))
        pixel_count += x.numel()
    return {"mse": square_error / pixel_count, "mae": absolute_error / pixel_count}


@torch.inference_mode()
def residual_maps(model: nn.Module, images: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    maps = np.empty((len(images), images.shape[-2], images.shape[-1]), dtype=np.float32)
    offset = 0
    for (x,) in data_loader(images, 4 if images.shape[-1] >= 256 else 16):
        x = x.to(device)
        maps[offset:offset + len(x)] = (model(x) - x).abs().squeeze(1).cpu().numpy()
        offset += len(x)
    return maps


def full_resolution_scores(residuals: np.ndarray, smoothing: int):
    for start in range(0, len(residuals), 8):
        score = torch.from_numpy(residuals[start:start + 8, None])
        if smoothing > 9:
            # Separable filtering keeps large validation windows inexpensive.
            score = torch.from_numpy(uniform_filter(score.numpy(), size=(1, 1, smoothing, smoothing), mode="mirror"))
        elif smoothing > 1:
            score = F.avg_pool2d(F.pad(score, (smoothing // 2,) * 4, mode="reflect"), smoothing, 1)
        if score.shape[-1] != 512:
            score = F.interpolate(score, size=(512, 512), mode="bilinear", align_corners=False)
        yield start, score[:, 0].numpy()


def confusion_metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    divide = lambda a, b: float(a / b) if b else 0.0
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "precision": divide(tp, tp + fp), "recall": divide(tp, tp + fn),
            "f1": divide(2 * tp, 2 * tp + fp + fn),
            "iou": divide(tp, tp + fp + fn), "accuracy": divide(tp + tn, tp + fp + fn + tn)}


def calibrate(residuals: np.ndarray, truth: np.ndarray) -> dict:
    """Choose smoothing and pixel threshold using training-partition validation only."""
    candidates = []
    options = (1, 3, 5, 9, 17, 25, 33) if residuals.shape[-1] >= 256 else (1, 3, 5, 9)
    for smoothing in options:
        positive, negative = np.zeros(BINS, dtype=np.int64), np.zeros(BINS, dtype=np.int64)
        for start, scores in full_resolution_scores(residuals, smoothing):
            labels = truth[start:start + len(scores)]
            bins = np.clip((scores * BINS).astype(np.int32), 0, BINS - 1)
            positive += np.bincount(bins[labels], minlength=BINS)
            negative += np.bincount(bins[~labels], minlength=BINS)
        tp, fp = np.cumsum(positive[::-1])[::-1], np.cumsum(negative[::-1])[::-1]
        fn = positive.sum() - tp
        f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        index = int(np.argmax(f1))
        candidates.append({"smoothing": smoothing, "threshold": index / BINS,
                           **confusion_metrics(tp[index], fp[index], fn[index], negative.sum() - fp[index])})
    selected = max(candidates, key=lambda item: item["f1"])
    return {"selected": selected, "candidates": candidates,
            "threshold_source": "200 normal + 150 defective images from official Train only"}


def score_masks(residuals: np.ndarray, truth: np.ndarray, smoothing: int, threshold: float) -> dict:
    tp = fp = fn = tn = 0
    for start, scores in full_resolution_scores(residuals, smoothing):
        labels = truth[start:start + len(scores)]
        prediction = scores >= threshold
        tp += int(np.count_nonzero(prediction & labels))
        fp += int(np.count_nonzero(prediction & ~labels))
        fn += int(np.count_nonzero(~prediction & labels))
        tn += int(np.count_nonzero(~prediction & ~labels))
    return confusion_metrics(tp, fp, fn, tn)


def train_one(config: Config, training: np.ndarray, validation: np.ndarray,
              calibration_images: np.ndarray, calibration_masks: np.ndarray,
              device: torch.device) -> dict:
    directory = RESULTS / config.name
    directory.mkdir(parents=True, exist_ok=True)
    seed_everything()
    model = build_model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_function = F.mse_loss if config.loss == "mse" else F.l1_loss
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loader = data_loader(training, config.batch_size, shuffle=True)
    history, best = [], float("inf")
    started = time.monotonic()
    for epoch in range(1, config.epochs + 1):
        epoch_started = time.monotonic()
        model.train()
        sum_loss = count = 0
        for (x,) in loader:
            x = x.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                prediction = model(x)
                loss = loss_function(prediction, x)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {config.name}, epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            sum_loss += float(loss.detach()) * len(x)
            count += len(x)
        validation_result = reconstruction_metrics(model, validation, device)
        objective = validation_result["mse" if config.loss == "mse" else "mae"]
        row = {"epoch": epoch, "train_objective": sum_loss / count,
               "validation_mse": validation_result["mse"], "validation_mae": validation_result["mae"],
               "seconds": time.monotonic() - epoch_started}
        history.append(row)
        write_json(directory / "history.json", history)
        if objective < best:
            best = objective
            torch.save({"config": asdict(config), "state_dict": model.state_dict(),
                        "epoch": epoch, "validation_objective": objective}, directory / "best.pt")
        print(json.dumps({"experiment": config.name, **row}), flush=True)
    checkpoint = torch.load(directory / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    residuals = residual_maps(model, calibration_images, device)
    calibration = calibrate(residuals, calibration_masks)
    result = {"config": asdict(config), "parameters": sum(p.numel() for p in model.parameters()),
              "best_epoch": checkpoint["epoch"], "train_metrics": reconstruction_metrics(model, training, device),
              "validation_normal_metrics": reconstruction_metrics(model, validation, device),
              "calibration": calibration, "seconds": time.monotonic() - started}
    write_json(directory / "result.json", result)
    print(json.dumps({"finished": config.name, "validation_f1": calibration["selected"]["f1"],
                      "seconds": result["seconds"]}), flush=True)
    return result


def train(names: list[str] | None = None) -> None:
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    write_json(RESULTS / "environment.json", {"torch": torch.__version__, "cuda": torch.version.cuda,
               "device": str(device), "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
               "numpy": np.__version__, "seed": SEED})
    splits = create_splits()
    current_size = None
    training = validation = calibration_images = calibration_masks = None
    for config in CONFIGS:
        if names and config.name not in names:
            continue
        if (RESULTS / config.name / "result.json").exists():
            print(f"Existing completed result: {config.name}; skipping", flush=True)
            continue
        if current_size != config.image_size:
            training = validation = calibration_images = calibration_masks = None
            training, _ = load_arrays(splits["train_normal"], config.image_size)
            validation, _ = load_arrays(splits["validation_normal"], config.image_size)
            calibration_images, calibration_masks = load_arrays(
                splits["validation_normal"] + splits["validation_defective"], config.image_size, masks=True)
            current_size = config.image_size
        train_one(config, training, validation, calibration_images, calibration_masks, device)
    select_model()


def select_model() -> None:
    results = [json.loads(path.read_text(encoding="utf-8")) for path in RESULTS.glob("*/result.json")]
    if results:
        selected = max(results, key=lambda item: item["calibration"]["selected"]["f1"])
        write_json(RESULTS / "selection.json", {"selected": selected["config"]["name"],
                   "criterion": "highest validation pixel F1; no Test images used",
                   "validation_f1": selected["calibration"]["selected"]["f1"],
                   "completed_experiments": [item["config"]["name"] for item in results]})


def recalibrate() -> None:
    """Recompute expanded full-resolution validation windows; never access Test."""
    seed_everything()
    splits = json.loads((RESULTS / "splits.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, truth = load_arrays(splits["validation_normal"] + splits["validation_defective"], 512, masks=True)
    for config in CONFIGS:
        if config.image_size != 512:
            continue
        path = RESULTS / config.name / "result.json"
        result = json.loads(path.read_text(encoding="utf-8"))
        checkpoint = torch.load(path.parent / "best.pt", map_location=device, weights_only=True)
        model = build_model(config).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        residuals = residual_maps(model, images, device)
        result.setdefault("calibration_small_windows", result["calibration"])
        result["calibration"] = calibrate(residuals, truth)
        write_json(path, result)
        print(json.dumps({"recalibrated": config.name, "selected": result["calibration"]["selected"]}), flush=True)
    select_model()


def evaluate() -> None:
    seed_everything()
    selection = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    splits = json.loads((RESULTS / "splits.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = list(dict.fromkeys(["sample_baseline", selection["selected"]]))
    for name in names:
        result = json.loads((RESULTS / name / "result.json").read_text(encoding="utf-8"))
        images, truth = load_arrays(splits["test"], result["config"]["image_size"], masks=True)
        model = build_model(Config(**result["config"])).to(device)
        checkpoint = torch.load(RESULTS / name / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        residuals = residual_maps(model, images, device)
        settings = result["calibration"]["selected"]
        evaluation = {"experiment": name, "selected_before_test": selection,
                      "images": len(images), "normal_images": 1000, "defective_images": 150,
                      "input_size": [result["config"]["image_size"]] * 2, "evaluation_mask_size": [512, 512],
                      "reconstruction": reconstruction_metrics(model, images, device),
                      "pixel_metrics": score_masks(residuals, truth, settings["smoothing"], settings["threshold"]),
                      "smoothing": settings["smoothing"], "threshold": settings["threshold"]}
        write_json(RESULTS / name / "test.json", evaluation)
        example_indices = [next(index for index, record in enumerate(splits["test"]) if not record["defective"])]
        example_indices += [index for index, record in enumerate(splits["test"]) if record["defective"]][:2]
        np.savez_compressed(RESULTS / name / "test_examples.npz", residuals=residuals[example_indices], indices=example_indices)
        print(json.dumps(evaluation), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate", "check", "calibrate"])
    parser.add_argument("--experiments", nargs="+")
    args = parser.parse_args()
    if args.command == "train":
        train(args.experiments)
    elif args.command == "evaluate":
        evaluate()
    elif args.command == "calibrate":
        recalibrate()
    else:
        for config in CONFIGS:
            model = build_model(config)
            prediction = model(torch.rand(2, 1, config.image_size, config.image_size))
            assert prediction.shape == (2, 1, config.image_size, config.image_size)
            print(config.name, sum(p.numel() for p in model.parameters()), tuple(prediction.shape))


if __name__ == "__main__":
    main()

"""Normal-only denoising autoencoder with reproducible synthetic corruptions.

This is our own small reconstruction model, inspired by the use of synthetic
anomalies in reconstruction methods; it is not an implementation of DRAEM.
Real anomalous images and masks never enter its optimizer or checkpoint criterion.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import hw2
import optimize_hw2 as v2


@dataclass
class Settings:
    seed: int = 42
    width: int = 16
    patch_size: int = 256
    batch_size: int = 8
    epochs: int = 50
    learning_rate: float = .001
    patience: int = 12
    repair_weight: float = .2


class DenoisingAutoencoder(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.LeakyReLU(.2),
                                 nn.Conv2d(b, b, 3, padding=1), nn.LeakyReLU(.2))
        self.e1, self.e2, self.e3 = block(1, width), block(width, width*2), block(width*2, width*4)
        self.middle = block(width*4, width*8)
        self.d3, self.d2, self.d1 = block(width*12, width*4), block(width*6, width*2), block(width*3, width)
        self.head = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(F.avg_pool2d(a, 2))
        c = self.e3(F.avg_pool2d(b, 2))
        z = self.middle(F.avg_pool2d(c, 2))
        for block, skip in ((self.d3, c), (self.d2, b), (self.d1, a)):
            z = block(torch.cat((F.interpolate(z, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip), 1))
        # Residual reconstruction permits the model to preserve normal fine texture.
        return (x + self.head(z)).clamp(0, 1)


def corrupt(x, generator):
    """Random signed, curved Gaussian strokes; samples use no real defect masks."""
    n, _, h, w = x.shape
    rand = lambda shape: torch.rand(shape, generator=generator, device=x.device)
    yy, xx = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij")
    yy, xx = yy[None, None], xx[None, None]
    angle = rand((n, 1, 1, 1)) * (2 * np.pi)
    cx, cy = (.15 + .7 * rand((n, 1, 1, 1))) * w, (.15 + .7 * rand((n, 1, 1, 1))) * h
    u = (xx - cx) * torch.cos(angle) + (yy - cy) * torch.sin(angle)
    v = -(xx - cx) * torch.sin(angle) + (yy - cy) * torch.cos(angle)
    half_length = 6 + 40 * rand((n, 1, 1, 1))
    curvature = (rand((n, 1, 1, 1)) - .5) * 8
    sigma = .45 + 1.1 * rand((n, 1, 1, 1))
    bend = curvature * (u / half_length).square()
    envelope = torch.exp(-.5 * ((u / half_length).abs() ** 8))
    stroke = torch.exp(-.5 * ((v - bend) / sigma).square()) * envelope
    signed_amplitude = (.12 + .65 * rand((n, 1, 1, 1))) * torch.where(rand((n, 1, 1, 1)) < .5, -1., 1.)
    present = (rand((n, 1, 1, 1)) > .15).float()
    noise = torch.randn(x.shape, generator=generator, device=x.device) * .005
    corrupted = (x + present * stroke * signed_amplitude + noise).clamp(0, 1)
    mask = (present * stroke > .05).float()
    return corrupted, mask


def objective(prediction, target, mask, weight):
    squared = (prediction - target).square()
    ordinary = squared.mean()
    repair = (squared * mask).sum() / mask.sum().clamp_min(1)
    return ordinary + weight * repair


def crops(images, indices, size, rng, augment):
    batch = np.empty((len(indices), 1, size, size), np.float32)
    for j, i in enumerate(indices):
        y, x = rng.integers(0, 513 - size, size=2) if augment else (128, 128)
        patch = images[i, 0, y:y+size, x:x+size]
        if augment and rng.random() < .5:
            patch = patch[:, ::-1]
        if augment and rng.random() < .5:
            patch = patch[::-1, :]
        batch[j, 0] = patch
    return torch.from_numpy(batch)


@torch.inference_mode()
def validate(model, images, settings, device):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(20261006)
    rng = np.random.default_rng(20261006)
    losses, clean_losses, repair_losses = [], [], []
    for start in range(0, len(images), settings.batch_size):
        indices = np.arange(start, min(start+settings.batch_size, len(images)))
        clean = crops(images, indices, settings.patch_size, rng, False).to(device)
        noisy, mask = corrupt(clean, generator)
        restored = model(noisy)
        losses.append(float(objective(restored, clean, mask, settings.repair_weight)) * len(indices))
        clean_losses.append(float(F.mse_loss(model(clean), clean)) * len(indices))
        repair_losses.append(float(((restored - clean).square() * mask).sum() / mask.sum().clamp_min(1)) * len(indices))
    return {"objective": sum(losses)/len(images), "clean_mse": sum(clean_losses)/len(images),
            "synthetic_repair_mse": sum(repair_losses)/len(images)}


def train(seed):
    settings = Settings(seed=seed)
    hw2.seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    directory = hw2.RESULTS / f"denoise_seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "training_result.json").exists():
        print("Completed model exists", flush=True)
        return
    splits = v2.read(hw2.RESULTS / "splits.json")
    training, _ = hw2.load_arrays(splits["train_normal"], 512)
    validation, _ = hw2.load_arrays(splits["validation_normal"], 512)
    model = DenoisingAutoencoder(settings.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings.epochs, eta_min=5e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    history, best, stale = [], float("inf"), 0
    for epoch in range(1, settings.epochs + 1):
        began = time.monotonic()
        model.train()
        indices = rng.permutation(len(training))
        total = 0.
        for start in range(0, len(indices), settings.batch_size):
            batch = indices[start:start+settings.batch_size]
            clean = crops(training, batch, settings.patch_size, rng, True).to(device)
            noisy, mask = corrupt(clean, generator)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                prediction = model(noisy)
                loss = objective(prediction, clean, mask, settings.repair_weight)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite denoising objective")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(batch)
        val = validate(model, validation, settings, device)
        row = {"epoch": epoch, "training_objective": total/len(training), "validation": val,
               "learning_rate": optimizer.param_groups[0]["lr"], "seconds": time.monotonic()-began}
        history.append(row)
        hw2.write_json(directory / "history.json", history)
        if val["objective"] < best:
            best, stale = val["objective"], 0
            torch.save({"settings": asdict(settings), "state_dict": model.state_dict(), "epoch": epoch}, directory / "best.pt")
        else:
            stale += 1
        scheduler.step()
        print(json.dumps({"seed": seed, **row}), flush=True)
        if stale >= settings.patience:
            break
    best_state = torch.load(directory / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_state["state_dict"])
    result = {"settings": asdict(settings), "best_epoch": best_state["epoch"],
              "parameters": sum(p.numel() for p in model.parameters()),
              "validation_normal": validate(model, validation, settings, device),
              "train_normal": validate(model, training[:200], settings, device),
              "criterion": "normal-only fixed synthetic repair objective; real defect labels not used",
              "training_images": [r["image"] for r in splits["train_normal"]]}
    hw2.write_json(directory / "training_result.json", result)
    print(json.dumps({"completed": seed, "best_epoch": best_state["epoch"], "validation": result["validation_normal"]}), flush=True)


@torch.inference_mode()
def cache_validation(seed):
    hw2.seed_everything(seed)
    directory = hw2.RESULTS / f"denoise_seed{seed}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(directory / "best.pt", map_location=device, weights_only=True)
    model = DenoisingAutoencoder(state["settings"]["width"]).to(device)
    model.load_state_dict(state["state_dict"])
    model.eval()
    images = np.load(v2.CACHE / "images.npy", mmap_mode="r")
    destination = v2.CACHE / f"denoise_seed{seed}.npy"
    residuals = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float32, shape=images.shape)
    for start in range(0, len(images), 4):
        x = torch.from_numpy(np.array(images[start:start+4, None])).to(device)
        residuals[start:start+len(x)] = (model(x) - x).squeeze(1).cpu().numpy()
    residuals.flush()
    print("Validation residuals cached", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "cache"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "train":
        train(args.seed)
    else:
        cache_validation(args.seed)

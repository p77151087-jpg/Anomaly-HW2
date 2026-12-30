"""Normal-only AE bottleneck dropout with matched from-scratch controls.

Eight new AEs are trained from scratch at fixed resolution and epoch budget.
The two denoising AEs, extraction settings and geometry policy stay fixed.
Official Test image access is blocked; checkpoint selection never uses defect F1.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F
import hw2
import optimize_hw2 as v2
import geometry_hw2 as geom
import ensemble_hw2 as ensemble
import multiscale_hw2 as multi
import round4_hw2 as v4

OUT = hw2.RESULTS / 'optimization_v12'
CACHE = hw2.ROOT / '.cache/ae_dropout_v12'
PROBABILITIES = (0., .05, .10, .20)
TRAIN_SEEDS = (42, 123)
FOLD_SEEDS = (20261006, 20261016)
CONFIG = hw2.Config('compact_fullres', image_size=512, batch_size=4, epochs=20)
DEPENDENCIES = ['hw2.py', 'optimize_hw2.py', 'geometry_hw2.py', 'ensemble_hw2.py',
                'multiscale_hw2.py', 'round4_hw2.py', 'scripts/check_round7.py']
ADOPTION = dict(minimum_difference_from_matched_no_dropout=.003,
                require_all_four_seed_combinations=True,
                require_paired_lower_bound_above_zero=True,
                require_positive_paired_difference_from_original_ae=True,
                maximum_geometry_fit_minus_held=.10,
                maximum_normal_validation_minus_training_mse_ratio=.10,
                selected_epoch=20, selected_training_seed_if_adopted=42)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def name(p, seed): return f'ae_dropout_{round(p * 100):02d}_seed{seed}'


def weights_sha(state):
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        digest.update(key.encode()); digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class DropoutAutoencoder(hw2.CompactAutoencoder):
    def __init__(self, probability):
        super().__init__(CONFIG.width, CONFIG.depth, CONFIG.activation)
        self.dropout = nn.Dropout2d(probability)

    def forward(self, x):
        return self.decoder(self.dropout(self.encoder(x)))


def install_test_guard():
    forbidden = (hw2.ROOT / 'data/Class8/Test').resolve()
    def audit(event, args):
        if event == 'open' and args and isinstance(args[0], (str, bytes, Path)):
            candidate = Path(args[0]).resolve()
            if candidate == forbidden or forbidden in candidate.parents:
                raise RuntimeError('Round 12 forbids reading official Test images or labels.')
    sys.addaudithook(audit)


def prepare():
    path = OUT / 'input_protocol.json'
    if path.exists():
        protocol = v2.read(path)
        assert protocol['source_sha256'] == sha(__file__)
        return protocol
    frozen = v2.read(v4.OUT / 'frozen_selection.json')
    for source, digest in frozen['source_sha256'].items(): assert sha(hw2.ROOT / source) == digest
    for checkpoint, digest in frozen['checkpoint_sha256'].items(): assert sha(hw2.RESULTS / checkpoint) == digest
    splits = v2.read(hw2.RESULTS / 'splits.json')
    training = splits['train_normal']; validation = splits['validation_normal'] + splits['validation_defective']
    assert len(training) == 800 and len(validation) == 350
    assert all(not r['defective'] and r['mask'] is None for r in training)
    assert {r['image'] for r in training}.isdisjoint(r['image'] for r in validation)
    protocol = dict(source_sha256=sha(__file__), dependency_sha256={s: sha(hw2.ROOT / s) for s in DEPENDENCIES},
        probabilities=list(PROBABILITIES), training_seeds=list(TRAIN_SEEDS), fold_seeds=list(FOLD_SEEDS),
        config=asdict(CONFIG), adoption=ADOPTION, geometry_config=frozen['config'],
        training_images=[r['image'] for r in training],
        validation_images=[r['image'] for r in validation],
        original_checkpoint_sha256=frozen['checkpoint_sha256'],
        validation_cache_sha256={n: sha(v2.CACHE / n) for n in
            ['images.npy', 'truth.npy', 'denoise_seed42.npy', 'denoise_seed123.npy']},
        original_components_sha256=sha(multi.OUT / 'validation_components.json'),
        official_test_loaded=False, test_image_access_guard=True,
        placement='Dropout2d after the complete compact AE encoder, before the decoder; no decoder dropout.',
        description='From-scratch matched initialization for each training seed, same 800 normal images, fixed 20 epochs, Adam MSE FP16 training and FP32 eval. Dropout RNG is isolated; minibatch order is matched across probabilities. Eval-mode clean normal train/validation reconstruction losses are comparable. Final epoch is fixed before training; normal validation curves are diagnostics, not checkpoint selection. Two existing denoising AEs, RMS3 threshold .06, border8, closing3, area12 and elongation1.5 stay fixed. Geometry uses the already frozen round-four config and fitting-fold weak labels only. All real validation images were used in earlier development, so this remains a repeated validation benchmark.')
    hw2.write_json(path, protocol)
    return protocol


def isolated_forward(model, x, seed):
    devices = [x.device.index or 0] if x.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        return model(x)


def train(p, seed, training, validation):
    protocol = prepare(); directory = OUT / name(p, seed); directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'training_result.json').exists():
        report = v2.read(directory / 'training_result.json')
        assert report['source_sha256'] == sha(__file__)
        assert report['checkpoint_sha256'] == sha(directory / 'last.pt')
        print('Completed AE retained: ' + directory.name, flush=True); return
    if (directory / 'history.json').exists(): raise RuntimeError('Preserve incomplete run before restarting.')
    hw2.seed_everything(seed); device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DropoutAutoencoder(p).to(device); initial_hash = weights_sha(model.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG.learning_rate)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    order_generator = torch.Generator().manual_seed(seed)
    history = []; started = time.monotonic()
    for epoch in range(1, CONFIG.epochs + 1):
        began = time.monotonic(); model.train(); loss_total = 0.; count = 0
        indices = torch.randperm(len(training), generator=order_generator).numpy()
        order_sha = hashlib.sha256(indices.tobytes()).hexdigest()
        for batch, start in enumerate(range(0, len(indices), CONFIG.batch_size)):
            ix = indices[start:start + CONFIG.batch_size]
            x = torch.from_numpy(training[ix]).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
                output = isolated_forward(model, x, 3300000 + seed * 100000 + epoch * 1000 + batch)
                loss = F.mse_loss(output, x)
            if not torch.isfinite(loss): raise RuntimeError('Non-finite AE objective.')
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            loss_total += float(loss.detach()) * len(ix); count += len(ix)
        fitted = hw2.reconstruction_metrics(model, training[:200], device)
        held = hw2.reconstruction_metrics(model, validation, device)
        row = dict(epoch=epoch, train_dropout_objective=loss_total / count,
            normal_eval_train_probe=fitted, normal_validation=held,
            eval_normal_mse_gap=held['mse'] - fitted['mse'],
            eval_normal_mse_gap_ratio=(held['mse'] - fitted['mse']) / fitted['mse'],
            minibatch_order_sha256=order_sha, seconds=time.monotonic() - began)
        history.append(row); hw2.write_json(directory / 'history.json', history)
        print(json.dumps(dict(model=directory.name, **row)), flush=True)
    torch.save(dict(state_dict=model.cpu().state_dict(), config=asdict(CONFIG), probability=p,
                    seed=seed, epoch=CONFIG.epochs, initial_weights_sha256=initial_hash), directory / 'last.pt')
    model.to(device)
    fitted = hw2.reconstruction_metrics(model, training, device)
    held = hw2.reconstruction_metrics(model, validation, device)
    result = dict(config=asdict(CONFIG), probability=p, seed=seed, selected_epoch=CONFIG.epochs,
        selection='Fixed final epoch 20, not selected by validation MSE or defect F1.',
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        training_images=protocol['training_images'], initial_weights_sha256=initial_hash,
        clean_eval_training=fitted, clean_eval_validation_normal=held,
        eval_normal_mse_gap=held['mse'] - fitted['mse'],
        eval_normal_mse_gap_ratio=(held['mse'] - fitted['mse']) / fitted['mse'],
        normal_validation_mse_minimum_epoch_for_diagnosis=min(history, key=lambda r: r['normal_validation']['mse'])['epoch'],
        checkpoint_sha256=sha(directory / 'last.pt'), history_sha256=sha(directory / 'history.json'),
        source_sha256=sha(__file__), input_protocol_sha256=sha(OUT / 'input_protocol.json'),
        official_test_loaded=False, seconds=time.monotonic() - started)
    hw2.write_json(directory / 'training_result.json', result)
    print(json.dumps(dict(finished_ae=directory.name, train_mse=fitted['mse'], held_mse=held['mse'])), flush=True)
    del model; torch.cuda.empty_cache()


@torch.inference_mode()
def residuals(p, seed):
    directory = OUT / name(p, seed); target = CACHE / name(p, seed); target.mkdir(parents=True, exist_ok=True)
    report = v2.read(directory / 'training_result.json'); assert report['checkpoint_sha256'] == sha(directory / 'last.pt')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state = torch.load(directory / 'last.pt', map_location='cpu', weights_only=True)
    model = DropoutAutoencoder(p).to(device); model.load_state_dict(state['state_dict']); model.eval()
    images = np.load(v2.CACHE / 'images.npy', mmap_mode='r'); assert images.shape == (350, 512, 512)
    output = np.lib.format.open_memmap(target / 'signed.npy', mode='w+', dtype=np.float32, shape=images.shape)
    for start in range(0, len(images), 4):
        x = torch.from_numpy(np.array(images[start:start + 4, None])).to(device)
        output[start:start + len(x)] = (model(x) - x)[:, 0].cpu().numpy()
    output.flush()
    hw2.write_json(directory / 'residual_cache.json', dict(images=350, signed_sha256=sha(target / 'signed.npy'),
        checkpoint_sha256=sha(directory / 'last.pt'), eval_dropout_disabled=True, official_test_loaded=False))
    del model; torch.cuda.empty_cache()


def components(original, a, b):
    agreement = ensemble.combine(original, a, b)
    score = v2.score_map(agreement, 'squared', 3, 8)
    signed = (a + b) / 2
    found = v2.extract_components(score, .06)
    for c in found:
        c['curve_features'] = geom.curve_features(score, c)
        c['multiscale'] = multi.feature_block(score, c)
        c['polarity'] = multi.polarity_features(signed, c)
    return found, score


def extract(p, seed):
    directory = OUT / name(p, seed)
    original = np.load(CACHE / name(p, seed) / 'signed.npy', mmap_mode='r')
    a = np.load(v2.CACHE / 'denoise_seed42.npy', mmap_mode='r')
    b = np.load(v2.CACHE / 'denoise_seed123.npy', mmap_mode='r')
    labels = v2.read(multi.OUT / 'validation_components.json')
    truth = np.load(v2.CACHE / 'truth.npy', mmap_mode='r')
    entries = []; raw_counts = []
    for i, old in enumerate(labels):
        found, score = components(original[i], a[i], b[i])
        raw_counts.append(v2.direct_metrics(score >= .06, truth[i]).tolist())
        entry = dict(image=old['image'], defective=old['defective'],
            components=[{k: value.tolist() if isinstance(value, np.ndarray) else value for k, value in c.items()} for c in found])
        if 'label_geometry' in old:
            entry['label_geometry'] = old['label_geometry']
            if found:
                entry['diagnostic_nearest_component'] = int(np.argmin([np.linalg.norm(c['center'] - np.array(old['label_geometry']['center'])) for c in found]))
        entries.append(entry)
    hw2.write_json(directory / 'validation_components.json', entries)
    hw2.write_json(directory / 'raw_ensemble.json', dict(counts=raw_counts,
        pixel_metrics=hw2.confusion_metrics(*np.sum(raw_counts, 0)),
        description='Uncalibrated ensemble residual threshold .06 before weak-ellipse geometry; diagnostic only.'))


def validate(p, seed, fold_seed):
    protocol = prepare(); directory = OUT / name(p, seed)
    entries = v2.read(directory / 'validation_components.json')
    truth = np.load(v2.CACHE / 'truth.npy', mmap_mode='r')
    config = protocol['geometry_config']; labels = [e['defective'] for e in entries]
    report = dict(probability=p, training_seed=seed, fold_seed=fold_seed, config=config,
        source_sha256=sha(__file__), components_sha256=sha(directory / 'validation_components.json'),
        input_protocol_sha256=sha(OUT / 'input_protocol.json'), official_test_loaded=False, folds=[])
    for fold, (fit, held) in enumerate(StratifiedKFold(5, shuffle=True, random_state=fold_seed).split(entries, labels)):
        models = multi.fit(entries, fit, config)
        held_counts = np.array([v2.direct_metrics(multi.predict({'components': entries[i]['components']}, models, config), truth[i]) for i in held])
        fitting_counts = np.array([v2.direct_metrics(multi.predict({'components': entries[i]['components']}, models, config), truth[i]) for i in fit])
        row = dict(fold=fold, fitting_indices=fit.tolist(), held_out_indices=held.tolist(),
            held_out_counts=held_counts.tolist(), fitting_counts=fitting_counts.tolist(),
            held_out=hw2.confusion_metrics(*held_counts.sum(0)), fitting=hw2.confusion_metrics(*fitting_counts.sum(0)),
            models=[v4.export(m, 'classifier' if i == 1 else 'regression') for i, m in enumerate(models)])
        report['folds'].append(row)
    report['out_of_fold'] = hw2.confusion_metrics(*np.sum([np.sum(row['held_out_counts'], 0) for row in report['folds']], 0))
    hw2.write_json(directory / f'validation_{fold_seed}.json', report)
    print(json.dumps(dict(model=directory.name, fold_seed=fold_seed, held_f1=report['out_of_fold']['f1'])), flush=True)


def run(seed):
    prepare(); splits = v2.read(hw2.RESULTS / 'splits.json')
    training, _ = hw2.load_arrays(splits['train_normal'], 512)
    validation = np.load(v2.CACHE / 'images.npy', mmap_mode='r')[:200, None]
    for p in PROBABILITIES:
        train(p, seed, training, validation)
        residuals(p, seed); extract(p, seed)
        for fold_seed in FOLD_SEEDS: validate(p, seed, fold_seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run'])
    parser.add_argument('--seed', type=int, choices=TRAIN_SEEDS, default=TRAIN_SEEDS[0])
    args = parser.parse_args(); install_test_guard()
    with threadpool_limits(limits=4):
        if args.command == 'prepare': prepare()
        else: run(args.seed)

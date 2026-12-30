"""Fixed-weight AE inference augmentation; Train-only repeated validation."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import sys
import time
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import round3_hw2 as v3
import round4_hw2 as v4
from ae_dropout_v12 import components

OUT = hw2.RESULTS / 'optimization_v13'
CACHE = hw2.ROOT / '.cache/tta_v13'
MODEL_NAMES = ('compact_fullres', 'denoise_seed42', 'denoise_seed123')
AGGREGATIONS = ('flips_mean', 'd4_mean', 'd4_median')
VARIANTS = ('baseline', 'flips_mean', 'd4_mean', 'd4_median', 'd4_denoisers_mean')
FOLD_SEEDS = (20261006, 20261016)
VIEWS = tuple((k, flip) for k in range(4) for flip in (False, True))
FLIP_INDICES = (0, 1, 4, 5)
DEPENDENCIES = ['hw2.py', 'optimize_hw2.py', 'denoise_hw2.py', 'geometry_hw2.py',
                'ensemble_hw2.py', 'multiscale_hw2.py', 'round3_hw2.py', 'round4_hw2.py',
                'ae_dropout_v12.py', 'scripts/check_round7.py']
ADOPTION = dict(minimum_f1_improvement_each_split=.003, paired_95_lower_bound_above_zero=True,
                maximum_geometry_fit_minus_held=.10, maximum_normal_validation_minus_training_mse_ratio=.10,
                require_both_split_seeds=True, no_test_selection=True)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install_test_guard():
    forbidden = (hw2.ROOT / 'data/Class8/Test').resolve()
    def audit(event, args):
        if event == 'open' and args and isinstance(args[0], (str, Path)):
            path = Path(args[0]).resolve()
            if path == forbidden or forbidden in path.parents:
                raise RuntimeError('Round 13 validation forbids official Test image access.')
    sys.addaudithook(audit)


def prepare():
    path = OUT / 'input_protocol.json'
    if path.exists():
        result = v2.read(path); assert result['source_sha256'] == sha(__file__); return result
    frozen = v2.read(v4.OUT / 'frozen_selection.json')
    prior = v2.read(hw2.RESULTS / 'optimization_v12/verification.json')
    assert prior['passed'] and not prior['adopt_candidate']
    for source, digest in frozen['source_sha256'].items(): assert sha(hw2.ROOT / source) == digest
    for checkpoint, digest in frozen['checkpoint_sha256'].items(): assert sha(hw2.RESULTS / checkpoint) == digest
    splits = v2.read(hw2.RESULTS / 'splits.json')
    training = splits['train_normal']; validation = splits['validation_normal'] + splits['validation_defective']
    assert len(training) == 800 and len(validation) == 350 and all(not r['defective'] for r in training)
    assert {r['image'] for r in training}.isdisjoint(r['image'] for r in validation)
    result = dict(source_sha256=sha(__file__), dependency_sha256={s: sha(hw2.ROOT / s) for s in DEPENDENCIES},
        checkpoint_sha256=frozen['checkpoint_sha256'], prior_verification_sha256=sha(hw2.RESULTS / 'optimization_v12/verification.json'),
        variants=list(VARIANTS), aggregations=list(AGGREGATIONS), views=VIEWS, flip_indices=FLIP_INDICES,
        fold_seeds=list(FOLD_SEEDS), geometry_config=frozen['config'], adoption=ADOPTION,
        training_images=[r['image'] for r in training], validation_images=[r['image'] for r in validation],
        validation_cache_sha256={n: sha(v2.CACHE / n) for n in ['images.npy', 'truth.npy', 'signed.npy', 'denoise_seed42.npy', 'denoise_seed123.npy']},
        original_components_sha256=sha(multi.OUT / 'validation_components.json'),
        official_test_loaded=False, neural_weights_fixed=True, batch_size=4, precision='FP32 eval; no stochastic dropout',
        description='No NN training or checkpoint selection. Identity, rotations 90/180/270 and horizontal flips form eight exact pixel permutations. Each AE reconstruction is inverse-transformed BEFORE signed residual aggregation. Compare four-flip mean, eight-view mean, eight-view midpoint median, and eight-view mean on denoisers only. Reuse the original three frozen AEs, detector threshold .06, RMS3, border8, closing3, area12 and elongation1.5. Freeze the historical round-four geometry policy, but refit geometry using each outer fitting fold only. Compare with the original AE pipeline under identical fixed policy and image folds, not historical nested scores. All validation images were reused during earlier development; this is not a fresh holdout.')
    hw2.write_json(path, result); return result


def transform(x, view):
    k, flip = view; result = torch.rot90(x, k, (-2, -1))
    return torch.flip(result, (-1,)).contiguous() if flip else result.contiguous()


def inverse(x, view):
    k, flip = view
    if flip: x = torch.flip(x, (-1,))
    return torch.rot90(x, -k, (-2, -1)).contiguous()


@torch.inference_mode()
def infer(model, x):
    aligned = torch.stack([inverse(model(transform(x, view)), view) for view in VIEWS])
    ordered = aligned.sort(dim=0).values
    return {'identity': aligned[0] - x,
            'flips_mean': aligned[list(FLIP_INDICES)].mean(0) - x,
            'd4_mean': aligned.mean(0) - x,
            'd4_median': (ordered[3] + ordered[4]) * .5 - x}


def sources(variant):
    if variant == 'baseline': return [(v2.CACHE / n) for n in ['signed.npy', 'denoise_seed42.npy', 'denoise_seed123.npy']]
    if variant == 'd4_denoisers_mean':
        return [v2.CACHE / 'signed.npy', *[CACHE / 'd4_mean' / f'{n}.npy' for n in MODEL_NAMES[1:]]]
    return [CACHE / variant / f'{name}.npy' for name in MODEL_NAMES]


@torch.inference_mode()
def cache():
    protocol = prepare(); hw2.seed_everything()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); models = v3.load_models('ensemble', device)
    images = np.load(v2.CACHE / 'images.npy', mmap_mode='r')
    outputs = {}
    for agg in AGGREGATIONS:
        (CACHE / agg).mkdir(parents=True, exist_ok=True)
        for name in MODEL_NAMES:
            outputs[agg, name] = np.lib.format.open_memmap(CACHE / agg / f'{name}.npy', mode='w+', dtype=np.float32, shape=images.shape)
    started = time.monotonic()
    for start in range(0, 350, 4):
        x = torch.from_numpy(np.array(images[start:start + 4, None])).to(device)
        for name, model in models.items():
            result = infer(model, x)
            for agg in AGGREGATIONS: outputs[agg, name][start:start+len(x)] = result[agg][:, 0].cpu().numpy()
        if start % 40 == 0: print(f'TTA validation cache {min(start+4,350)}/350', flush=True)
    for array in outputs.values(): array.flush()
    hw2.write_json(OUT / 'residual_cache.json', dict(source_sha256=sha(__file__),
        input_protocol_sha256=sha(OUT / 'input_protocol.json'), images=350, views_per_model=8,
        signed_sha256={path.relative_to(CACHE).as_posix(): sha(path) for agg in AGGREGATIONS for path in sources(agg)},
        official_test_loaded=False, seconds=time.monotonic()-started))


@torch.inference_mode()
def normal_reconstruction():
    prepare(); hw2.seed_everything()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); models = v3.load_models('ensemble', device)
    splits = v2.read(hw2.RESULTS / 'splits.json'); training, _ = hw2.load_arrays(splits['train_normal'], 512)
    validation = np.load(v2.CACHE / 'images.npy', mmap_mode='r')[:200, None]
    records = []
    for split, images in [('training', training), ('validation', validation)]:
        totals = {(name, agg): np.zeros(2, np.float64) for name in MODEL_NAMES for agg in ('identity', *AGGREGATIONS)}
        for start in range(0, len(images), 4):
            x = torch.from_numpy(np.array(images[start:start+4])).to(device)
            for name, model in models.items():
                result = infer(model, x)
                for agg, tensor in result.items():
                    value = tensor.double(); totals[name, agg] += [float(value.square().sum()), float(value.abs().sum())]
            if start % 100 == 0: print(f'TTA normal {split} {min(start+4,len(images))}/{len(images)}', flush=True)
        for (name, agg), total in totals.items():
            records.append(dict(split=split, model=name, aggregation=agg, images=len(images), mse=total[0]/images.size, mae=total[1]/images.size))
    hw2.write_json(OUT / 'normal_reconstruction.json', dict(records=records, input_protocol_sha256=sha(OUT / 'input_protocol.json'),
        source_sha256=sha(__file__), official_test_loaded=False, evaluated_normal_images=1000))


def extract(variant):
    directory = OUT / variant; arrays = [np.load(path, mmap_mode='r') for path in sources(variant)]
    original = v2.read(multi.OUT / 'validation_components.json'); truth = np.load(v2.CACHE / 'truth.npy', mmap_mode='r')
    entries = []; raw = []
    for i, old in enumerate(original):
        found, score = components(*(array[i] for array in arrays))
        entry = dict(image=old['image'], defective=old['defective'], components=[{k: value.tolist() if isinstance(value, np.ndarray) else value for k, value in c.items()} for c in found])
        if 'label_geometry' in old:
            entry['label_geometry'] = old['label_geometry']
            if found:
                entry['diagnostic_nearest_component'] = int(np.argmin([np.linalg.norm(c['center'] - np.array(old['label_geometry']['center'])) for c in found]))
        entries.append(entry); raw.append(v2.direct_metrics(score >= .06, truth[i]).tolist())
    hw2.write_json(directory / 'validation_components.json', entries)
    hw2.write_json(directory / 'raw_ensemble.json', dict(counts=raw, pixel_metrics=hw2.confusion_metrics(*np.sum(raw,0))))


def validate(variant, seed):
    protocol = prepare(); directory = OUT / variant; entries = v2.read(directory / 'validation_components.json')
    truth = np.load(v2.CACHE / 'truth.npy', mmap_mode='r'); config = protocol['geometry_config']
    report = dict(variant=variant, fold_seed=seed, config=config, source_sha256=sha(__file__),
        input_protocol_sha256=sha(OUT / 'input_protocol.json'), components_sha256=sha(directory / 'validation_components.json'),
        official_test_loaded=False, folds=[])
    for fold, (fit, held) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(entries, [e['defective'] for e in entries])):
        models = multi.fit(entries, fit, config)
        fitting = [v2.direct_metrics(multi.predict({'components': entries[i]['components']}, models, config), truth[i]).tolist() for i in fit]
        measured = [v2.direct_metrics(multi.predict({'components': entries[i]['components']}, models, config), truth[i]).tolist() for i in held]
        report['folds'].append(dict(fold=fold, fitting_indices=fit.tolist(), held_out_indices=held.tolist(),
            fitting_counts=fitting, held_out_counts=measured, fitting=hw2.confusion_metrics(*np.sum(fitting,0)), held_out=hw2.confusion_metrics(*np.sum(measured,0)),
            models=[v4.export(m, 'classifier' if i == 1 else 'regression') for i, m in enumerate(models)]))
    report['out_of_fold'] = hw2.confusion_metrics(*np.sum([np.sum(f['held_out_counts'],0) for f in report['folds']],0))
    hw2.write_json(directory / f'validation_{seed}.json', report)
    print(dict(variant=variant, fold_seed=seed, f1=report['out_of_fold']['f1']), flush=True)


def run():
    prepare(); cache(); normal_reconstruction()
    for variant in VARIANTS:
        extract(variant)
        for seed in FOLD_SEEDS: validate(variant, seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('command', choices=['prepare', 'run'])
    args = parser.parse_args(); install_test_guard()
    with threadpool_limits(limits=4):
        if args.command == 'prepare': prepare()
        else: run()

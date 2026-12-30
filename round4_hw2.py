"""Freeze Train-validation decisions, then evaluate the fourth round once."""
from __future__ import annotations
import argparse
import hashlib
import json
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from scipy.special import expit
import hw2
import optimize_hw2 as v2
import geometry_hw2 as geom
import ensemble_hw2 as ensemble
import round3_hw2 as v3
import multiscale_hw2 as multi

OUT = hw2.RESULTS / 'optimization_v4'


def export(model, kind='regression'):
    if model is None:
        return None
    scaler, estimator = model.steps[0][1], model.steps[1][1]
    result = {'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(), 'kind': kind}
    if hasattr(estimator, 'dual_coef_'):
        result.update(kernel_x=estimator.X_fit_.tolist(), dual=estimator.dual_coef_.tolist(), gamma=estimator.gamma)
    else:
        result.update(coefficients=estimator.coef_.tolist(), intercept=np.asarray(estimator.intercept_).tolist())
    return result


class FrozenEstimator:
    def __init__(self, spec):
        self.spec = spec

    def predict(self, x):
        spec = self.spec
        z = (np.asarray(x)-spec['mean']) / spec['scale']
        if 'kernel_x' in spec:
            trained = np.asarray(spec['kernel_x'])
            squared = np.maximum(np.sum(z*z, 1)[:, None] + np.sum(trained*trained, 1)[None] - 2*z@trained.T, 0)
            return np.exp(-spec['gamma']*squared) @ np.asarray(spec['dual'])
        return z @ np.asarray(spec['coefficients']).T + spec['intercept']

    def predict_proba(self, x):
        p = expit(self.predict(x)).ravel()
        return np.column_stack((1-p, p))


def restore(specs):
    return tuple(FrozenEstimator(s) if s is not None else None for s in specs)


def freeze():
    if (OUT / 'test.json').exists():
        print('Completed Test protected; no refreeze')
        return
    entries = v2.read(multi.OUT / 'validation_components.json')
    labels = np.array([e['defective'] for e in entries])
    truth = np.load(v2.CACHE / 'truth.npy', mmap_mode='r')
    folds = list(StratifiedKFold(3, shuffle=True, random_state=20261017).split(entries, labels))
    rows = []
    for config in multi.candidates():
        counts = np.zeros(4, np.int64)
        for training, validation in folds:
            models = multi.fit(entries, training, config)
            counts += multi.metrics(entries, truth, validation, models, config)
        rows.append({'config': config, **hw2.confusion_metrics(*counts)})
    config = max(rows, key=lambda r: r['f1'])['config']
    models = multi.fit(entries, np.arange(len(entries)), config)
    specs = [export(model, 'classifier' if i == 1 else 'regression') for i, model in enumerate(models)]
    frozen_models = restore(specs)
    components = [c for e in entries for c in e['components'] if multi.eligible(c)]
    x = np.array([multi.inputs(c, config['form']) for c in components])
    assert np.allclose(models[0].predict(x), frozen_models[0].predict(x), atol=1e-8, rtol=1e-8)
    if models[1] is not None:
        x = np.array([multi.inputs(c, 'shape') for c in components])
        assert np.allclose(models[1].predict_proba(x), frozen_models[1].predict_proba(x), atol=1e-10)
    for entry in entries:
        assert np.array_equal(multi.predict(entry, models, config), multi.predict({'components': entry['components']}, frozen_models, config))
    sources = [*v3.SOURCES, 'multiscale_hw2.py', 'round4_hw2.py']
    previous = v2.read(v3.OUT / 'frozen_selection.json')
    result = {'frozen_at': v3.now(), 'config': config, 'final_cv': rows, 'models': specs,
              'nested_validation': v2.read(multi.OUT / 'nested_cv.json'),
              'repeat_validation': v2.read(multi.OUT / 'nested_repeat.json'),
              'source_sha256': {name: hashlib.sha256((hw2.ROOT/name).read_bytes()).hexdigest() for name in sources},
              'checkpoint_sha256': previous['checkpoint_sha256'],
              'export_and_label_independence_verified': True,
              'protocol': 'Real normal images train neural weights; real Train weak masks fit regularized geometry and logistic component filter. Repeated validation and fourth use of official Test: not fresh independent holdout.'}
    hw2.write_json(OUT / 'frozen_selection.json', result)
    print(json.dumps({'frozen': config, 'final_cv_f1': max(r['f1'] for r in rows)}), flush=True)


def predict(original, denoised42, denoised123, frozen_models, config):
    agreement = ensemble.combine(original, denoised42, denoised123)
    score = v2.score_map(agreement, 'squared', 3, 8)
    signed = (denoised42+denoised123)/2
    components = v2.extract_components(score, .06)
    for c in components:
        c['curve_features'] = geom.curve_features(score, c)
        c['multiscale'] = multi.feature_block(score, c)
        c['polarity'] = multi.polarity_features(signed, c)
    return multi.predict({'components': components}, frozen_models, config)


@torch.inference_mode()
def evaluate():
    if (OUT / 'test.json').exists():
        print('Completed Test retained; not rerunning')
        return
    frozen = v2.read(OUT / 'frozen_selection.json')
    for name, value in frozen['source_sha256'].items():
        assert hashlib.sha256((hw2.ROOT/name).read_bytes()).hexdigest() == value
    for name, value in frozen['checkpoint_sha256'].items():
        assert hashlib.sha256((hw2.RESULTS/name).read_bytes()).hexdigest() == value
    hw2.seed_everything()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    networks = v3.load_models('ensemble', device)
    models = restore(frozen['models'])
    records = v2.read(hw2.RESULTS / 'splits.json')['test']
    counts, image_counts = np.zeros(4, np.int64), np.zeros(4, np.int64)
    per_image, examples = [], []
    fixed = [0] + [i for i, row in enumerate(records) if row['defective']][:2]
    for start in range(0, len(records), 4):
        images, truth = hw2.load_arrays(records[start:start+4], 512, masks=True)
        x = torch.from_numpy(images).to(device)
        residuals = {name: (model(x)-x).squeeze(1).cpu().numpy() for name, model in networks.items()}
        for j in range(len(images)):
            i = start+j
            prediction = predict(*(residuals[name][j] for name in ('compact_fullres', 'denoise_seed42', 'denoise_seed123')), models, frozen['config'])
            measured = v2.direct_metrics(prediction, truth[j])
            counts += measured
            defective, predicted = records[i]['defective'], bool(prediction.any())
            category = 0 if defective and predicted else (1 if predicted else (2 if defective else 3))
            image_counts[category] += 1
            per_image.append({'image': records[i]['image'], 'defective': defective, 'counts': measured.tolist(), 'image_category': category})
            if i in fixed:
                examples.append({'index': i, 'image': images[j, 0], 'truth': truth[j], 'prediction': prediction})
        if start % 200 == 0:
            print('Frozen round-4 Test', min(start+4, len(records)), '/', len(records), flush=True)
    old_rows = v2.read(v3.OUT / 'test_per_image.json')
    assert [r['image'] for r in old_rows] == [r['image'] for r in per_image]
    before, after = np.asarray([r['counts'] for r in old_rows]), np.asarray([r['counts'] for r in per_image])
    rng = np.random.default_rng(42)
    bootstrap, difference = [], []
    for _ in range(1000):
        index = rng.integers(len(records), size=len(records))
        a = hw2.confusion_metrics(*after[index].sum(0))['f1']
        b = hw2.confusion_metrics(*before[index].sum(0))['f1']
        bootstrap.append(a)
        difference.append(a-b)
    result = {'evaluated_at': v3.now(), 'frozen_at': frozen['frozen_at'], 'config': frozen['config'],
              'images': len(records), 'pixel_metrics': hw2.confusion_metrics(*counts),
              'image_metrics_separate': hw2.confusion_metrics(*image_counts),
              'pixel_bootstrap_95_interval': np.quantile(bootstrap, [.025, .975]).tolist(),
              'paired_improvement_95_interval': np.quantile(difference, [.025, .975]).tolist(),
              'goal_achieved_pixel_f1_over_096': hw2.confusion_metrics(*counts)['f1'] > .96,
              'reconstruction': 'Identical neural weights and preprocessing as round 3; only geometry/filter changed.',
              'limitation': 'Fourth evaluation on same official Test. Validation reused adaptively. Bootstrap omits model-selection uncertainty. Geometry and filter use real Train weak masks.'}
    hw2.write_json(OUT / 'test_per_image.json', per_image)
    hw2.write_json(OUT / 'test.json', result)
    np.savez_compressed(OUT / 'test_examples.npz', indices=[r['index'] for r in examples],
                        **{key: np.stack([r[key] for r in examples]) for key in ('image', 'truth', 'prediction')})
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['freeze', 'evaluate'])
    args = parser.parse_args()
    {'freeze': freeze, 'evaluate': evaluate}[args.command]()

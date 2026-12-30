"""Independent Round25 loss, training, nested-selection and dense-mask audit.

Run only after the frozen experiment finishes. This audits Train validation;
the audit hook prohibits reading any actual official Test file.
"""
from pathlib import Path
import hashlib
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits
import fourier_v25 as new
from qa.preflight_fourier25 import independent

YY, XX = np.mgrid[:512, :512]


def metric(counts):
    tp, fp, fn, tn = [int(x) for x in counts]
    def div(a, b):
        return float(a / b) if b else 0.
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=div(tp, tp + fp), recall=div(tp, tp + fn),
                f1=div(2 * tp, 2 * tp + fp + fn), iou=div(tp, tp + fp + fn),
                accuracy=div(tp + tn, tp + fp + fn + tn))


def independent_mask(entry, models, config):
    """Scalar full-grid ellipse equation; no production rasterizer/shape helper."""
    mask = np.zeros((512, 512), bool)
    regressor, classifier, pose = models
    for component in entry['components']:
        if component['area'] < new.multi.MIN_AREA or component['elongation'] < new.multi.MIN_ELONGATION:
            continue
        if classifier is not None:
            probability = classifier.predict_proba([new.multi.inputs(component, 'shape')])[0, 1]
            if probability < .5:
                continue
        value = regressor.predict([new.multi.inputs(component, config['form'])])[0]
        if config['form'] == 'logquad':
            value = np.exp(value)
        if config['form'].startswith('ratio'):
            value = value * max(component['axes'][1], 1.)
        if pose is not None:
            value = np.concatenate((value[:2], pose.predict([new.base.geom.features(component, 'pose')])[0][2:]))
        axes = np.clip(value[:2], [2, 4], [50, 120])
        center = np.asarray(component['center'], np.float64)
        vectors = np.asarray(component['vectors'], np.float64)
        if len(value) > 2:
            center = center + np.clip(value[2:4], -10, 10) @ vectors.T
            angle = np.clip(value[4], -.4, .4)
            vectors = vectors @ np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        dy, dx = YY - center[0], XX - center[1]
        minor = (dy * vectors[0, 0] + dx * vectors[1, 0]) / axes[0]
        major = (dy * vectors[0, 1] + dx * vectors[1, 1]) / axes[1]
        mask |= minor * minor + major * major <= 1.
    return mask


def direct(mask, truth):
    return np.array([np.count_nonzero(mask & truth), np.count_nonzero(mask & ~truth),
                     np.count_nonzero(~mask & truth), np.count_nonzero(~mask & ~truth)], np.int64)


def verify_predictions(entries, truth, indices, specifications, config, saved):
    models = new.restore_models(specifications)
    measured = []
    for index in indices:
        clean = {'components': entries[index]['components']}
        predicted = independent_mask(clean, models, config)
        assert np.array_equal(predicted, new.multi.predict(clean, models, config))
        if index % 70 == 0:
            poisoned = dict(clean, label_geometry={'axes': [999, 999], 'center': [-999, -999]},
                            defective=not entries[index]['defective'], diagnostic_nearest_component=-1)
            assert np.array_equal(predicted, new.multi.predict(poisoned, models, config))
        values = direct(predicted, truth[index])
        assert int(values.sum()) == 512 * 512
        measured.append(values)
    assert np.array_equal(measured, saved)
    return len(indices)


@torch.inference_mode()
def training_check(seed, training, normal, images, device, protocol):
    directory = new.directory('ffl', seed)
    result = new.v2.read(directory / 'training_result.json')
    history = new.v2.read(directory / 'history.json')
    control = new.v2.read(new.directory('mse', seed) / 'training_result.json')
    assert result['source_sha256'] == new.sha(new.ROOT / 'fourier_v25.py')
    assert result['input_protocol_sha256'] == new.sha(new.OUT / 'input_protocol.json')
    assert result['history_sha256'] == new.sha(directory / 'history.json')
    assert result['checkpoint_sha256'] == new.sha(directory / 'last.pt')
    assert not result['official_test_loaded']
    assert result['training_images'] == protocol['training_images'] and result['selected_epoch'] == 20
    assert result['parameters'] == 518129 and [r['epoch'] for r in history] == list(range(1, 21))
    old = new.v2.read(new.directory('mse', seed) / 'history.json')
    assert [r['minibatch_order_sha256'] for r in history] == [r['minibatch_order_sha256'] for r in old]
    generator = torch.Generator().manual_seed(seed)
    for row in history:
        indices = torch.randperm(800, generator=generator).numpy()
        assert hashlib.sha256(indices.tobytes()).hexdigest() == row['minibatch_order_sha256']
        assert np.isfinite([row['training_objective'], row['training_mse_term'], row['training_ffl_term']]).all()
        assert 0 <= row['training_ffl_term'] <= row['training_mse_term'] + 1e-7
        assert abs(row['training_objective'] - row['training_mse_term'] - row['training_ffl_term']) < 1e-8
    new.hw2.seed_everything(seed)
    model = new.controls.DropoutAutoencoder(0.).to(device)
    assert new.controls.weights_sha(model.state_dict()) == result['initial_weights_sha256'] == control['initial_weights_sha256']
    state = torch.load(directory / 'last.pt', map_location='cpu', weights_only=True)
    assert state['epoch'] == 20 and state['loss_weight'] == 1. and state['seed'] == seed
    assert state['config'] == protocol['config'] and state['initial_weights_sha256'] == result['initial_weights_sha256']
    assert state['ffl_settings'] == protocol['ffl_settings'] == new.FFL_SETTINGS
    model.load_state_dict(state['state_dict'])
    model.eval()
    fit = new.hw2.reconstruction_metrics(model, training, device)
    held = new.hw2.reconstruction_metrics(model, normal, device)
    for actual, saved in [(fit, result['clean_eval_training']), (held, result['clean_eval_validation_normal'])]:
        for key in actual:
            assert np.isclose(actual[key], saved[key], rtol=1e-6, atol=1e-10)
    assert np.isclose((held['mse'] - fit['mse']) / fit['mse'], result['eval_normal_mse_gap_ratio'], atol=1e-7)
    residual_record = new.v2.read(directory / 'residual_cache.json')
    assert not residual_record['official_test_loaded']
    assert residual_record['checkpoint_sha256'] == result['checkpoint_sha256']
    signed_path = new.cache_dir('ffl', seed) / 'signed.npy'
    assert residual_record['signed_sha256'] == new.sha(signed_path)
    signed = np.load(signed_path, mmap_mode='r')
    assert signed.shape == (350, 512, 512) and signed.dtype == np.float32
    maximum = 0.
    for start in range(0, 350, 4):
        x = torch.from_numpy(np.array(images[start:start + 4, None])).to(device)
        fresh = (model(x) - x)[:, 0].cpu().numpy()
        maximum = max(maximum, float(np.max(np.abs(fresh - signed[start:start + len(x)]))))
    assert maximum < 1e-4
    formula_error = 0.
    for array, index in [(training, 0), (training, 799), (normal, 0), (normal, 199)]:
        x = torch.from_numpy(np.array(array[index:index + 1])).to(device)
        pred = model(x)
        measured = float(new.focal_frequency(pred, x))
        expected, _, uniform, _ = independent(pred.cpu().numpy(), x.cpu().numpy())
        formula_error = max(formula_error, abs(measured - expected))
        assert abs(measured - expected) < 2e-6 and measured <= uniform + 2e-6
    del model
    torch.cuda.empty_cache()
    return dict(seed=seed, normal_mse_gap_ratio=result['eval_normal_mse_gap_ratio'],
                fresh_residual_max_error=maximum, epochs_verified=20, minibatch_orders_verified=20,
                independent_ffl_examples_verified=4, independent_ffl_max_error=formula_error)


def bootstrap(first, second):
    rng = np.random.default_rng(51)
    differences = []
    for _ in range(2000):
        indices = rng.integers(350, size=350)
        differences.append(metric(second[indices].sum(0))['f1'] - metric(first[indices].sum(0))['f1'])
    return np.quantile(differences, [.025, .975]).tolist()


def independent_rows(inner):
    rows = []
    for seed in new.SEEDS:
        gap = new.v2.read(new.directory('ffl', seed) / 'training_result.json')['eval_normal_mse_gap_ratio']
        for fold_seed in new.FOLDS:
            report = new.v2.read(new.OUT / f'validation_{seed}_{fold_seed}_{inner}.json')
            matched = np.zeros((350, 4), np.int64)
            original = np.zeros_like(matched)
            for fold in report['folds']:
                matched[fold['held_out_indices']] = fold['candidates'][0]['held_out_counts']
                original[fold['held_out_indices']] = fold['original_counts']
            matched_metric, original_metric = metric(matched.sum(0)), metric(original.sum(0))
            for arm in ['primary', 0, 1]:
                counts = np.zeros_like(matched)
                gaps, selections = [], []
                for fold in report['folds']:
                    selected = fold['selected_index'] if arm == 'primary' else arm
                    candidate = fold['candidates'][selected]
                    counts[fold['held_out_indices']] = candidate['held_out_counts']
                    gaps.append(metric(np.asarray(candidate['fitting_counts']).sum(0))['f1'] - metric(np.asarray(candidate['held_out_counts']).sum(0))['f1'])
                    selections.append(selected)
                values = metric(counts.sum(0))
                rows.append(dict(arm=str(arm), training_seed=seed, fold_seed=fold_seed, inner_seed=inner, held_out=values,
                                 matched_control_f1=matched_metric['f1'], original_f1=original_metric['f1'],
                                 difference_matched=values['f1'] - matched_metric['f1'], difference_original=values['f1'] - original_metric['f1'],
                                 paired_matched_95=bootstrap(matched, counts), paired_original_95=bootstrap(original, counts),
                                 maximum_fit_minus_held=max(gaps), selected_indices=selections,
                                 normal_false_images=int(np.sum(counts[:200, 1] > 0)),
                                 matched_normal_false_images=int(np.sum(matched[:200, 1] > 0)),
                                 original_normal_false_images=int(np.sum(original[:200, 1] > 0)), neural_normal_mse_gap_ratio=gap))
    return rows


def independent_gate(rows):
    primary = [row for row in rows if row['arm'] == 'primary']
    assert len(primary) == 4
    return all(row['difference_matched'] > .003 and row['difference_original'] > .003
               and row['paired_matched_95'][0] > 0 and row['paired_original_95'][0] > 0
               and row['maximum_fit_minus_held'] < .10 and row['neural_normal_mse_gap_ratio'] < .10
               and row['normal_false_images'] <= min(row['matched_normal_false_images'], row['original_normal_false_images'])
               for row in primary)


def main():
    new.guard()
    protocol = new.prepare()
    digest = new.sha(new.OUT / 'input_protocol.json')
    preflight = new.v2.read(new.OUT / 'preflight.json')
    assert preflight['passed'] and preflight['input_protocol_sha256'] == digest and not preflight['official_test_loaded']
    splits = new.v2.read(new.hw2.RESULTS / 'splits.json')
    records = splits['train_normal']
    validation = splits['validation_normal'] + splits['validation_defective']
    assert len(records) == 800 and len(validation) == 350
    assert all(not row['defective'] and not row['mask'] for row in records)
    assert {row['image'] for row in records}.isdisjoint(row['image'] for row in validation)
    assert protocol['training_images'] == [row['image'] for row in records]
    assert protocol['validation_images'] == [row['image'] for row in validation]
    training, _ = new.hw2.load_arrays(records, 512, masks=False)
    images = np.load(new.v2.CACHE / 'images.npy', mmap_mode='r')
    truth = np.load(new.v2.CACHE / 'truth.npy', mmap_mode='r')
    assert images.shape == truth.shape == (350, 512, 512) and truth.dtype == bool
    normal = images[:200, None]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    trained = [training_check(seed, training, normal, images, device, protocol) for seed in new.SEEDS]
    del training
    a, b = [np.load(new.v2.CACHE / f'denoise_seed{seed}.npy', mmap_mode='r') for seed in new.SEEDS]
    original = new.v2.read(new.ORIGINAL / 'validation_components.json')
    labels = np.array([entry['defective'] for entry in original])
    assert labels.tolist() == [False] * 200 + [True] * 150
    entries_by_seed = {}
    components_checked = 0
    for seed in new.SEEDS:
        entries_by_seed[seed] = [new.v2.read(new.OUT / f'components_{seed}_{arm}.json') for arm in range(2)]
        for arm in new.ARMS:
            entries = entries_by_seed[seed][arm['index']]
            compact = np.load(new.cache_dir(arm['loss'], seed) / 'signed.npy', mmap_mode='r')
            assert len(entries) == 350
            for index, entry in enumerate(entries):
                assert entry['image'] == original[index]['image'] and entry['defective'] == original[index]['defective']
                assert entry.get('label_geometry') == original[index].get('label_geometry')
                actual = new.components(new.base_score([compact[index], a[index], b[index]]), (a[index] + b[index]) / 2)
                assert actual == entry['components']
                if actual and 'label_geometry' in entry:
                    nearest = int(np.argmin([np.linalg.norm(np.asarray(component['center']) - entry['label_geometry']['center']) for component in actual]))
                    assert entry['diagnostic_nearest_component'] == nearest
                components_checked += 1
        assert entries_by_seed[seed][0] == new.v2.read(new.directory('mse', seed) / 'validation_components.json')
    summary = new.v2.read(new.OUT / 'summary.json')
    assert not summary['official_test_loaded']
    assert summary['rows'] == independent_rows(new.INNER)
    assert summary['first_gate_passed'] == independent_gate(summary['rows'])
    inners = [new.INNER] + ([new.INNER_REPLICATION] if summary['first_gate_passed'] else [])
    held_verified = fit_verified = inner_verified = original_verified = 0
    config = protocol['geometry_config']
    for inner in inners:
        for seed in new.SEEDS:
            entries = entries_by_seed[seed]
            for fold_seed in new.FOLDS:
                report = new.v2.read(new.OUT / f'validation_{seed}_{fold_seed}_{inner}.json')
                assert not report['official_test_loaded'] and report['input_protocol_sha256'] == digest
                assert report['training_seed'] == seed and report['fold_seed'] == fold_seed and report['inner_seed'] == inner
                folds = list(StratifiedKFold(5, shuffle=True, random_state=fold_seed).split(original, labels))
                prior_matched = new.v2.read(new.directory('mse', seed) / f'validation_{fold_seed}.json')
                prior_original = new.v2.read(new.ORIGINAL / f'validation_{fold_seed}.json')
                assert len(report['folds']) == len(prior_matched['folds']) == len(prior_original['folds']) == 5
                seen = []
                for fold_number, (fold, (fitting, held), matched, origin) in enumerate(zip(report['folds'], folds, prior_matched['folds'], prior_original['folds'])):
                    assert fold['fold'] == fold_number
                    inner_fit, inner_held = train_test_split(fitting, test_size=.25, stratify=labels[fitting], random_state=inner + fold_number)
                    assert fold['fitting_indices'] == fitting.tolist() and fold['held_out_indices'] == held.tolist()
                    assert fold['inner_fitting_indices'] == inner_fit.tolist() and fold['inner_validation_indices'] == inner_held.tolist()
                    assert set(inner_fit).isdisjoint(inner_held) and set(inner_fit) | set(inner_held) == set(fitting)
                    assert set(fitting).isdisjoint(held) and len(fitting) == 280 and len(held) == 70
                    seen.extend(held.tolist())
                    assert len(fold['inner_history']) == len(fold['candidates']) == 2
                    expected_selection = max(range(2), key=lambda index: metric(np.asarray(fold['inner_history'][index]['inner_counts']).sum(0))['f1'])
                    assert fold['selected_index'] == expected_selection
                    for arm_index in range(2):
                        inner_row = fold['inner_history'][arm_index]
                        candidate = fold['candidates'][arm_index]
                        assert inner_row['candidate_index'] == candidate['candidate_index'] == arm_index
                        assert new.export_models(new.fit_models(entries[arm_index], inner_fit, config)) == inner_row['models']
                        assert new.export_models(new.fit_models(entries[arm_index], fitting, config)) == candidate['models']
                        inner_verified += verify_predictions(entries[arm_index], truth, inner_held, inner_row['models'], config, inner_row['inner_counts'])
                        held_verified += verify_predictions(entries[arm_index], truth, held, candidate['models'], config, candidate['held_out_counts'])
                        fit_verified += verify_predictions(entries[arm_index], truth, fitting, candidate['models'], config, candidate['fitting_counts'])
                        assert metric(np.asarray(inner_row['inner_counts']).sum(0))['f1'] == inner_row['inner_f1']
                        assert metric(np.asarray(candidate['held_out_counts']).sum(0)) == candidate['held_out']
                        assert metric(np.asarray(candidate['fitting_counts']).sum(0)) == candidate['fitting']
                    assert fold['candidates'][0]['held_out_counts'] == matched['held_out_counts']
                    assert fold['original_counts'] == origin['held_out_counts']
                    assert new.export_models(new.fit_models(original, fitting, config)) == fold['original_models']
                    original_verified += verify_predictions(original, truth, held, fold['original_models'], config, fold['original_counts'])
                    print(dict(training_seed=seed, fold_seed=fold_seed, fold=fold_number, independent_held_masks=held_verified), flush=True)
                assert sorted(seen) == list(range(350))
    adoption = summary['first_gate_passed']
    if adoption:
        extra = new.v2.read(new.OUT / 'replication_summary.json')
        assert not extra['official_test_loaded'] and extra['rows'] == independent_rows(new.INNER_REPLICATION)
        assert extra['gate_passed'] == independent_gate(extra['rows'])
        adoption = extra['gate_passed']
    repetitions = len(inners)
    assert components_checked == 1400 and held_verified == inner_verified == 2800 * repetitions
    assert fit_verified == 11200 * repetitions and original_verified == 1400 * repetitions
    # Repeat source/input integrity after the expensive audit as well.
    assert new.prepare() == protocol
    result = dict(passed=True, adopt_candidate=adoption, official_test_loaded=False, official_test_evaluation_rounds=5,
                  rows=summary['rows'], input_protocol_sha256=digest, source_sha256=protocol['source_sha256'],
                  training_audit=trained, components_recomputed=components_checked,
                  independent_held_masks_verified=held_verified, independent_fit_masks_verified=fit_verified,
                  independent_inner_masks_verified=inner_verified, original_masks_verified=original_verified,
                  matched_controls_exact=True, independent_ffl_examples_verified=sum(row['independent_ffl_examples_verified'] for row in trained),
                  maximum_independent_ffl_error=max(row['independent_ffl_max_error'] for row in trained),
                  inference_label_independence_verified=True, independent_summary_and_bootstrap_verified=True,
                  preregistered_gate_verified=True, limitations=protocol['limitations'])
    new.hw2.write_json(new.OUT / 'verification.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    with threadpool_limits(2):
        main()

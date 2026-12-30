"""Restore AE dropout weights, audit fold isolation, and compare matched controls."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import json
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import round4_hw2 as v4
import ae_dropout_v12 as new
from scripts.check_round7 import paired


def exported(models):
    return [v4.export(m, 'classifier' if i == 1 else 'regression') for i, m in enumerate(models)]


def counts(report):
    result = np.zeros((350, 4), np.int64); seen = []
    for fold in report['folds']:
        ix = fold['held_out_indices']; seen.extend(ix)
        result[ix] = fold['held_out_counts']
    assert sorted(seen) == list(range(350))
    assert hw2.confusion_metrics(*result.sum(0)) == report['out_of_fold']
    return result


def original_baselines(entries, truth, config):
    result = {}
    labels = [e['defective'] for e in entries]
    for seed in new.FOLD_SEEDS:
        measured = np.zeros((350, 4), np.int64)
        for fit, held in StratifiedKFold(5, shuffle=True, random_state=seed).split(entries, labels):
            models = multi.fit(entries, fit, config)
            for i in held:
                measured[i] = v2.direct_metrics(multi.predict({'components': entries[i]['components']}, models, config), truth[i])
        result[seed] = measured
    return result


@torch.inference_mode()
def verify_ae(p, seed, training, normal, images, protocol, device):
    directory = new.OUT / new.name(p, seed)
    result = v2.read(directory / 'training_result.json'); history = v2.read(directory / 'history.json')
    assert result['source_sha256'] == new.sha(ROOT / 'ae_dropout_v12.py')
    assert result['checkpoint_sha256'] == new.sha(directory / 'last.pt')
    assert result['history_sha256'] == new.sha(directory / 'history.json')
    assert result['input_protocol_sha256'] == new.sha(new.OUT / 'input_protocol.json')
    assert result['training_images'] == protocol['training_images']
    assert result['probability'] == p and result['seed'] == seed and result['parameters'] == 518129
    assert result['selected_epoch'] == 20 and [r['epoch'] for r in history] == list(range(1, 21))
    assert not result['official_test_loaded']
    hw2.seed_everything(seed); model = new.DropoutAutoencoder(p).to(device)
    assert new.weights_sha(model.state_dict()) == result['initial_weights_sha256']
    model.train(); x = torch.zeros((2, 1, 512, 512), device=device)
    before_cpu = torch.get_rng_state().clone()
    before_gpu = torch.cuda.get_rng_state(device).clone() if device.type == 'cuda' else None
    new.isolated_forward(model, x, 191)
    assert torch.equal(before_cpu, torch.get_rng_state())
    if before_gpu is not None: assert torch.equal(before_gpu, torch.cuda.get_rng_state(device))
    checkpoint = torch.load(directory / 'last.pt', map_location='cpu', weights_only=True)
    assert checkpoint['epoch'] == 20 and checkpoint['probability'] == p and checkpoint['seed'] == seed
    assert checkpoint['initial_weights_sha256'] == result['initial_weights_sha256']
    model.load_state_dict(checkpoint['state_dict']); model.eval()
    assert not model.dropout.training and model.dropout.p == p
    assert torch.equal(model.dropout(x), x)
    fitted = hw2.reconstruction_metrics(model, training, device)
    held = hw2.reconstruction_metrics(model, normal, device)
    for got, saved in [(fitted, result['clean_eval_training']), (held, result['clean_eval_validation_normal'])]:
        assert all(np.isclose(got[k], saved[k], rtol=1e-7, atol=1e-10) for k in got)
    ratio = (held['mse'] - fitted['mse']) / fitted['mse']
    assert np.isclose(ratio, result['eval_normal_mse_gap_ratio'], atol=1e-8)
    signed_path = new.CACHE / new.name(p, seed) / 'signed.npy'
    residual = v2.read(directory / 'residual_cache.json')
    assert new.sha(signed_path) == residual['signed_sha256']
    assert residual['checkpoint_sha256'] == result['checkpoint_sha256']
    signed = np.load(signed_path, mmap_mode='r')
    # cuDNN execution plans can produce tiny FP32 differences between processes.
    # Bound them, then separately restore final masks from the fresh residuals.
    fresh = np.empty(images.shape, np.float32); maximum_error = 0.; changed_images = []
    for start in range(0, 350, 4):
        x = torch.from_numpy(np.array(images[start:start + 4, None])).to(device)
        got = (model(x) - x)[:, 0].cpu().numpy()
        saved = signed[start:start + len(x)]
        maximum_error = max(maximum_error, float(np.max(np.abs(got - saved))))
        assert np.allclose(got, saved, atol=1e-4, rtol=0)
        fresh[start:start + len(x)] = got
        changed_images.extend(start+j for j in range(len(x)) if not np.array_equal(got[j], saved[j]))
    del model; torch.cuda.empty_cache()
    return result, history, signed, fresh, maximum_error, changed_images


def figures(rows, training_rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for j, seed in enumerate(new.TRAIN_SEEDS):
        for fold_seed in new.FOLD_SEEDS:
            chosen = [r for r in rows if r['training_seed'] == seed and r['fold_seed'] == fold_seed]
            axes[j].plot([r['probability'] for r in chosen], [r['held_out']['f1'] for r in chosen], 'o-', label=f'Fold seed {fold_seed}')
        axes[j].set_title(f'AE training seed {seed}'); axes[j].set_xlabel('Bottleneck dropout probability')
        axes[j].set_ylabel('Held-out pixel F1'); axes[j].grid(alpha=.2); axes[j].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(hw2.RESULTS / 'figures/round12_ae_dropout.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for j, seed in enumerate(new.TRAIN_SEEDS):
        for row in training_rows:
            if row['seed'] != seed: continue
            h = row['history']; p = row['probability']
            line, = axes[j].plot([r['epoch'] for r in h], [r['normal_validation']['mse'] for r in h], label=f'p={p:.2f} val')
            axes[j].plot([r['epoch'] for r in h], [r['normal_eval_train_probe']['mse'] for r in h], '--', color=line.get_color(), alpha=.7)
        axes[j].set_yscale('log'); axes[j].set_title(f'AE training seed {seed}')
        axes[j].set_xlabel('Epoch (fixed final checkpoint = 20)'); axes[j].set_ylabel('Clean eval-mode normal MSE')
        axes[j].grid(alpha=.2); axes[j].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(hw2.RESULTS / 'figures/round12_normal_losses.png', dpi=180); plt.close(fig)


def main():
    protocol = new.prepare(); new.install_test_guard()
    assert protocol['adoption'] == new.ADOPTION and protocol['config'] == new.asdict(new.CONFIG)
    for path, digest in protocol['dependency_sha256'].items(): assert new.sha(ROOT / path) == digest
    frozen = v2.read(v4.OUT / 'frozen_selection.json')
    for path, digest in frozen['source_sha256'].items(): assert new.sha(ROOT / path) == digest
    for path, digest in protocol['original_checkpoint_sha256'].items(): assert new.sha(hw2.RESULTS / path) == digest
    for path, digest in protocol['validation_cache_sha256'].items(): assert new.sha(v2.CACHE / path) == digest
    assert new.sha(multi.OUT / 'validation_components.json') == protocol['original_components_sha256']
    prior = v2.read(hw2.RESULTS / 'optimization_v11/verification.json')
    assert prior['passed'] and not prior['adopt_candidate']
    for path, digest in prior['source_sha256'].items(): assert new.sha(ROOT / path) == digest
    for path, digest in prior['checkpoint_sha256'].items(): assert new.sha(hw2.RESULTS / 'optimization_v11' / path) == digest
    splits = v2.read(hw2.RESULTS / 'splits.json')
    records = splits['train_normal']; validation = splits['validation_normal'] + splits['validation_defective']
    assert protocol['training_images'] == [r['image'] for r in records]
    assert protocol['validation_images'] == [r['image'] for r in validation]
    assert len(records) == 800 and all(not r['defective'] and r['mask'] is None for r in records)
    assert set(protocol['training_images']).isdisjoint(protocol['validation_images'])
    training, _ = hw2.load_arrays(records, 512)
    images = np.load(v2.CACHE / 'images.npy', mmap_mode='r'); normal = images[:200, None]
    truth = np.load(v2.CACHE / 'truth.npy', mmap_mode='r')
    a = np.load(v2.CACHE / 'denoise_seed42.npy', mmap_mode='r'); b = np.load(v2.CACHE / 'denoise_seed123.npy', mmap_mode='r')
    original = v2.read(multi.OUT / 'validation_components.json')
    config = protocol['geometry_config']; baselines = original_baselines(original, truth, config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = []; training_rows = []; restored_held = 0; restored_fit = 0; order_checked = 0
    numerical_checks = []; fresh_counts_total = 0
    for seed in new.TRAIN_SEEDS:
        initial_hash = None; orders = None; controls = {}
        for p in new.PROBABILITIES:
            result, history, signed, fresh, residual_error, changed_images = verify_ae(p, seed, training, normal, images, protocol, device)
            if initial_hash is None: initial_hash = result['initial_weights_sha256']
            assert result['initial_weights_sha256'] == initial_hash
            current_orders = [r['minibatch_order_sha256'] for r in history]
            if orders is None: orders = current_orders
            assert current_orders == orders; order_checked += len(history)
            training_rows.append(dict(probability=p, seed=seed, **{'result': result, 'history': history}))
            directory = new.OUT / new.name(p, seed); entries = v2.read(directory / 'validation_components.json')
            assert len(entries) == 350
            fresh_entries = [{'components': e['components']} for e in entries]
            # Re-extract all components with the same frozen detector, without labels.
            for i, entry in enumerate(entries):
                found, _ = new.components(signed[i], a[i], b[i])
                serial = [{k: value.tolist() if isinstance(value, np.ndarray) else value for k, value in c.items()} for c in found]
                assert serial == entry['components'] and entry['image'] == original[i]['image']
                assert entry.get('label_geometry') == original[i].get('label_geometry')
                if i in changed_images:
                    freshly_extracted, _ = new.components(fresh[i], a[i], b[i])
                    fresh_entries[i] = {'components': freshly_extracted}
            mask_drift_pixels = 0; maximum_image_mask_drift = 0; maximum_f1_drift = 0.
            labels = [e['defective'] for e in entries]
            for fold_seed in new.FOLD_SEEDS:
                report = v2.read(directory / f'validation_{fold_seed}.json'); measured = counts(report)
                assert report['source_sha256'] == protocol['source_sha256']
                assert report['input_protocol_sha256'] == new.sha(new.OUT / 'input_protocol.json')
                assert report['components_sha256'] == new.sha(directory / 'validation_components.json')
                assert report['config'] == config and not report['official_test_loaded']
                expected = list(StratifiedKFold(5, shuffle=True, random_state=fold_seed).split(entries, labels))
                fresh_counts = np.zeros((350, 4), np.int64)
                for fold, (fit, held) in zip(report['folds'], expected):
                    assert fold['fitting_indices'] == fit.tolist() and fold['held_out_indices'] == held.tolist()
                    assert len(fit) == 280 and len(held) == 70 and set(fit).isdisjoint(held)
                    # Seal all outer-held labels while refitting the geometry teacher.
                    sealed = [entry if i in set(fit) else {} for i, entry in enumerate(entries)]
                    assert exported(multi.fit(sealed, fit, config)) == fold['models']
                    models = v4.restore(fold['models'])
                    for indices, key, metric_key in [(held, 'held_out_counts', 'held_out'), (fit, 'fitting_counts', 'fitting')]:
                        got = np.array([v2.direct_metrics(multi.predict({'components': entries[i]['components']}, models, config), truth[i]) for i in indices])
                        assert np.array_equal(got, fold[key])
                        assert hw2.confusion_metrics(*got.sum(0)) == fold[metric_key]
                    for i in held:
                        reference_mask = multi.predict({'components': entries[i]['components']}, models, config)
                        fresh_mask = multi.predict(fresh_entries[i], models, config)
                        drift = int(np.count_nonzero(reference_mask != fresh_mask))
                        mask_drift_pixels += drift; maximum_image_mask_drift = max(maximum_image_mask_drift, drift)
                        assert drift <= 2
                        fresh_counts[i] = v2.direct_metrics(fresh_mask, truth[i])
                        fresh_counts_total += 1
                    # Direct production pipeline equals component-only inference.
                    i = int(held[0])
                    assert np.array_equal(v4.predict(signed[i], a[i], b[i], models, config), multi.predict({'components': entries[i]['components']}, models, config))
                    restored_held += len(held); restored_fit += len(fit)
                fresh_metric = hw2.confusion_metrics(*fresh_counts.sum(0))
                f1_drift = abs(fresh_metric['f1'] - report['out_of_fold']['f1'])
                assert f1_drift < 1e-5; maximum_f1_drift = max(maximum_f1_drift, f1_drift)
                if p == 0: controls[fold_seed] = measured
                control = controls[fold_seed]; baseline = baselines[fold_seed]
                row = dict(probability=p, training_seed=seed, fold_seed=fold_seed,
                    held_out=report['out_of_fold'], matched_no_dropout_f1=hw2.confusion_metrics(*control.sum(0))['f1'],
                    original_ae_f1=hw2.confusion_metrics(*baseline.sum(0))['f1'],
                    difference_from_no_dropout=hw2.confusion_metrics(*measured.sum(0))['f1']-hw2.confusion_metrics(*control.sum(0))['f1'],
                    paired_no_dropout_difference_95=paired(control, measured),
                    paired_original_ae_difference_95=paired(baseline, measured),
                    maximum_geometry_fit_minus_held=max(f['fitting']['f1']-f['held_out']['f1'] for f in report['folds']),
                    normal_mse_gap_ratio=result['eval_normal_mse_gap_ratio'])
                row['fresh_ae_residual_held_out'] = fresh_metric
                row['normal_images_with_candidate'] = sum(bool(e['components']) for e in entries[:200])
                row['defect_images_with_candidate'] = sum(bool(e['components']) for e in entries[200:])
                row['normal_components'] = sum(len(e['components']) for e in entries[:200])
                row['raw_ensemble_pixel_f1'] = v2.read(directory / 'raw_ensemble.json')['pixel_metrics']['f1']
                row['supports_adoption_this_combination'] = (p > 0 and row['difference_from_no_dropout'] > .003
                    and row['paired_no_dropout_difference_95'][0] > 0 and row['paired_original_ae_difference_95'][0] > 0
                    and row['maximum_geometry_fit_minus_held'] < .10 and row['normal_mse_gap_ratio'] < .10)
                rows.append(row)
                print(json.dumps(dict(verified=new.name(p, seed), fold_seed=fold_seed, f1=row['held_out']['f1'], gain=row['difference_from_no_dropout'])), flush=True)
            numerical_checks.append(dict(name=new.name(p, seed), maximum_residual_absolute_difference=residual_error,
                changed_residual_images=changed_images, total_held_mask_drift_pixels=mask_drift_pixels,
                maximum_image_mask_drift_pixels=maximum_image_mask_drift, maximum_held_f1_drift=maximum_f1_drift))
            del fresh
    candidates = [p for p in new.PROBABILITIES if p > 0 and all(r['supports_adoption_this_combination'] for r in rows if r['probability'] == p)]
    selected = max(candidates, key=lambda p: np.mean([r['held_out']['f1'] for r in rows if r['probability'] == p])) if candidates else None
    assert restored_held == 5600 and restored_fit == 22400 and order_checked == 160
    summaries = []
    for p in new.PROBABILITIES:
        chosen = [r for r in rows if r['probability'] == p]
        summaries.append(dict(probability=p, mean_validation_f1=float(np.mean([r['held_out']['f1'] for r in chosen])),
            minimum_validation_f1=min(r['held_out']['f1'] for r in chosen), maximum_validation_f1=max(r['held_out']['f1'] for r in chosen),
            positive_matched_comparisons=sum(r['difference_from_no_dropout'] > 0 for r in chosen),
            minimum_matched_difference=min(r['difference_from_no_dropout'] for r in chosen),
            maximum_matched_difference=max(r['difference_from_no_dropout'] for r in chosen)))
    result = dict(passed=True, adopt_candidate=bool(candidates), selected_probability=selected,
        selected_training_seed=42 if candidates else None, experiments=rows, training=training_rows,
        probability_summary=summaries, mean_f1_description='Unweighted arithmetic mean of four validation experiments; not a single pooled holdout score.',
        held_predictions_restored=restored_held, fitting_predictions_restored=restored_fit,
        ae_count=8, residual_images_restored=2800, clean_normal_training_evaluations_restored=6400,
        fresh_ae_residual_held_predictions_restored=fresh_counts_total, numerical_restoration=numerical_checks,
        residual_restoration_absolute_tolerance=1e-4, maximum_held_mask_pixel_tolerance=2, maximum_f1_restoration_tolerance=1e-5,
        clean_normal_validation_evaluations_restored=1600, matched_minibatch_signatures_verified=order_checked,
        identical_initialization_verified=True, fixed_final_epoch_verified=True, isolated_dropout_rng_verified=True,
        eval_dropout_disabled_verified=True, component_only_inference_verified=True, fitting_only_geometry_verified=True,
        prior_round11_sources_and_checkpoints_unchanged=True, original_ae_and_denoising_checkpoints_unchanged=True,
        official_test_loaded=False, official_test_evaluation_rounds=4,
        source_sha256={p: new.sha(ROOT / p) for p in ['ae_dropout_v12.py', 'scripts/check_round12.py', 'scripts/run_round12.py']},
        checkpoint_sha256={p.relative_to(new.OUT).as_posix(): new.sha(p) for p in sorted(new.OUT.glob('ae_dropout_*/last.pt'))},
        input_protocol_sha256=new.sha(new.OUT / 'input_protocol.json'),
        limitations='Only compact E7 AE bottleneck Dropout2d was changed; two denoising AEs and frozen geometry policy stay fixed. Final epoch 20 was fixed before training; historical E7 used a normal-validation-selected epoch 19. Matched no-dropout retraining and original-AE comparisons are both reported. Validation images were repeatedly used in earlier development. Bootstrap ignores fold dependence and adaptive selection. Small reconstruction gaps do not rule out segmentation or validation-set overfitting. No new official Test evaluation.')
    assert len(result['checkpoint_sha256']) == 8
    hw2.write_json(new.OUT / 'verification.json', result); figures(rows, training_rows)
    print(json.dumps(dict(passed=True, adopt=result['adopt_candidate'], selected_probability=selected, restored_held=restored_held)), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4): main()

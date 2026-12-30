"""Restore every dropout checkpoint and audit the matched comparison."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import bottleneck_hw2 as diag
import roi_hw2 as roi
import round4_hw2 as v4
import refine_v7 as previous
import synthetic_v8 as precise
import weak_synthetic_v9 as synthetic
import weak_transfer_v9 as transfer
import dropout_v11 as new
from scripts.check_round7 import fold_check, paired
from scripts.check_round9 import stored_counts

OUT = new.OUT


def exported(models):
    return [v4.export(m, 'classifier' if i == 1 else 'regression') for i, m in enumerate(models)]


def check_initial_model(config, checkpoint, device):
    hw2.seed_everything(9100)
    model = transfer.TransferHead(config, new.VARIANT, checkpoint).to(device)
    assert isinstance(model.head[2], torch.nn.Dropout) and model.head[2].p == config['dropout']
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert all(torch.equal(model.encoder.state_dict()[k].cpu(), v) for k, v in state['encoder_state'].items())
    assert all(p.requires_grad for p in model.encoder.parameters())
    base = torch.tensor([[.5, 1.8, .1, -.1, .15], [.6, 2., -.1, .2, -.2]], device=device)
    rng = new.rng_bytes(device)
    result, delta = new.isolated_forward(model, torch.zeros((2, 4, 192, 192), device=device),
                                        torch.zeros((2, 8), device=device), base, 71)
    assert new.rng_bytes(device) == rng and torch.equal(result, base) and not torch.count_nonzero(delta)
    layer = model.head[2]
    ones = torch.ones(8192, device=device)
    layer.train(); dropped = layer(ones)
    if config['dropout']:
        assert (dropped == 0).any() and (dropped != 0).any()
        assert torch.allclose(dropped[dropped != 0], ones[dropped != 0] / (1 - config['dropout']))
    else:
        assert torch.equal(dropped, ones)
    layer.eval(); before = new.rng_bytes(device)
    assert torch.equal(layer(ones), ones) and before == new.rng_bytes(device)
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    del model
    return initial


def compare_random_streams(reports):
    checked = 0
    for fold in range(5):
        for key in ('inner_history', 'fitting_history'):
            signatures = {}
            for report in reports:
                for row in report['folds'][fold][key]:
                    if 'sampling_sha256' not in row: continue
                    previous_value = signatures.setdefault(row['epoch'], row['sampling_sha256'])
                    assert previous_value == row['sampling_sha256']
                    checked += 1
    return checked


def figures(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    for j, seed in enumerate(new.SEEDS):
        selected = [row for row in rows if row['seed'] == seed]
        p = [row['probability'] for row in selected]
        axes[j].plot(p, [row['held_out']['f1'] for row in selected], 'o-', color='#326899')
        axes[j].axhline(selected[0]['kernel_f1'], color='#9b6928', linestyle='--', label='Kernel control')
        axes[j].set_title(f'Fold seed {seed}', fontsize=13)
        axes[j].set_ylabel('Held-out pixel F1', fontsize=13)
        axes[j].legend(fontsize=11)
        axes[j].set_xticks(p); axes[j].set_xlabel('Head dropout probability', fontsize=13)
        axes[j].tick_params(labelsize=11); axes[j].grid(alpha=.2)
    fig.suptitle('Dropout ablation on validation images', fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(hw2.RESULTS / 'figures/round11_dropout.png', dpi=170)
    plt.close(fig)


def main():
    protocol = v2.read(OUT / 'input_protocol.json')
    assert protocol['source_sha256'] == precise.sha(ROOT / 'dropout_v11.py')
    assert protocol['config'] == new.CONFIG and protocol['adoption'] == new.ADOPTION
    assert protocol['probabilities'] == list(new.PROBABILITIES) and protocol['seeds'] == list(new.SEEDS)
    assert not protocol['official_test_loaded']
    for source, digest in protocol['dependency_sha256'].items():
        assert precise.sha(ROOT / source) == digest
    assert precise.sha(synthetic.OUT / 'verification.json') == protocol['prior_verification_sha256']
    prior = v2.read(hw2.RESULTS / 'optimization_v10/verification.json')
    assert prior['passed'] and not prior['adopt_candidate']
    for source, digest in prior['source_sha256'].items():
        assert precise.sha(ROOT / source) == digest
    for checkpoint, digest in prior['checkpoint_sha256'].items():
        assert precise.sha(hw2.RESULTS / 'optimization_v10' / checkpoint) == digest
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    entries, manifest, data, truth = previous.load(new.CONFIG['size'])
    assert len(entries) == len(truth) == 350
    clean = [{'components': entry['components']} for entry in entries]
    clean_manifest = [{key: m[key] for key in ('image_index', 'component_index')} for m in manifest]
    inference_data = {key: data[key] for key in ('patches', 'features')}
    rows = []; checked = set(); verified = 0; rng_checks = 0; restored_fitting = 0
    allreports = {}; allcounts = {}
    for seed in new.SEEDS:
        reference = v2.read(multi.OUT / ('nested_cv.json' if seed == new.SEEDS[0] else 'nested_repeat.json'))
        baseline = np.zeros((350, 4), np.int64)
        for fold in reference['folds']:
            models = multi.fit(entries, fold['fitting_indices'], diag.BASE)
            for i in fold['held_out_indices']:
                baseline[i] = v2.direct_metrics(multi.predict(clean[i], models, diag.BASE), truth[i])
        kernel = hw2.confusion_metrics(*baseline.sum(0))
        reports = [v2.read(OUT / new.name(p, seed) / 'validation.json') for p in new.PROBABILITIES]
        controls = stored_counts(reports[1])
        old_name = 'weak_finetune' + ('' if seed == new.SEEDS[0] else '_repeat')
        old_counts = stored_counts(v2.read(synthetic.OUT / old_name / 'validation.json'))
        rng_checks += compare_random_streams(reports)
        for report in reports:
            config = report['config']; p = report['probability']; name = new.name(p, seed)
            assert config == {**new.CONFIG, 'dropout': p}
            assert report['fold_seed'] == seed and report['variant'] == new.VARIANT
            assert len(report['folds']) == 5 and not report['official_test_loaded']
            assert report['source_sha256'] == precise.sha(ROOT / 'dropout_v11.py')
            assert report['input_protocol_sha256'] == precise.sha(OUT / 'input_protocol.json')
            counts = stored_counts(report)
            for fold, original in zip(report['folds'], reference['folds']):
                fold_check(fold)
                assert fold['fitting_indices'] == original['fitting_indices']
                assert fold['held_out_indices'] == original['held_out_indices']
                for stage, indices in [('inner', fold['inner_fitting_indices']), ('outer', fold['fitting_indices'])]:
                    path = synthetic.OUT / fold[f'{stage}_pretraining_checkpoint']
                    assert precise.sha(path) == fold[f'{stage}_pretraining_sha256']
                    assert precise.sha(path) == protocol['checkpoint_sha256'][path.relative_to(synthetic.OUT).as_posix()]
                    state = torch.load(path, map_location='cpu', weights_only=True)
                    assert state['real_fitting_indices'] == sorted(indices)
                    if path not in checked:
                        initial = [check_initial_model({**new.CONFIG, 'dropout': prob}, path, device)
                                   for prob in new.PROBABILITIES]
                        assert all(all(torch.equal(initial[0][k], item[k]) for k in item) for item in initial)
                        checked.add(path)
                checkpoint_path = OUT / name / f"fold_{fold['fold']}.pt"
                checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
                assert checkpoint['config'] == config and checkpoint['variant'] == new.VARIANT
                assert checkpoint['pretraining_checkpoint'] == fold['outer_pretraining_checkpoint']
                models = v4.restore(checkpoint['teacher'])
                allowed = set(fold['fitting_indices'])
                sealed_entries = [entry if i in allowed else {} for i, entry in enumerate(entries)]
                sealed_models = multi.fit(sealed_entries, fold['fitting_indices'], diag.BASE)
                assert exported(sealed_models) == checkpoint['teacher']
                model = transfer.TransferHead(config, new.VARIANT,
                    synthetic.OUT / checkpoint['pretraining_checkpoint']).to(device) if checkpoint['state_dict'] is not None else None
                assert (model is None) == (fold['selected_epochs'] == 0)
                if model is not None:
                    model.load_state_dict(checkpoint['state_dict'])
                    ix = roi.patch_indices(manifest, fold['fitting_indices'])
                    assert np.array_equal(model.mean.cpu().numpy(), data['features'][ix].mean(0))
                    assert np.array_equal(model.std.cpu().numpy(), np.maximum(data['features'][ix].std(0), .0001))
                restored, metric = previous.evaluate(model, inference_data, clean_manifest, clean, truth,
                                                       fold['held_out_indices'], models, device)
                assert np.array_equal(restored, np.asarray(fold['held_out_counts'])) and metric == fold['held_out']
                _, fitted = previous.evaluate(model, inference_data, clean_manifest, clean, truth,
                                              fold['fitting_indices'], models, device)
                assert fitted == fold['fitting']
                verified += len(restored); restored_fitting += len(fold['fitting_indices'])
                del model; torch.cuda.empty_cache()
            fitting = hw2.confusion_metrics(*np.sum([[fold['fitting'][key] for key in ('tp', 'fp', 'fn', 'tn')]
                                                    for fold in report['folds']], 0))
            row = dict(name=name, probability=p, seed=seed, held_out=report['out_of_fold'], fitting=fitting,
                kernel_f1=kernel['f1'], difference_from_kernel=report['out_of_fold']['f1'] - kernel['f1'],
                paired_kernel_difference_95=paired(baseline, counts),
                matched_dropout_015_f1=reports[1]['out_of_fold']['f1'],
                difference_from_dropout_015=report['out_of_fold']['f1'] - reports[1]['out_of_fold']['f1'],
                paired_dropout_difference_95=paired(controls, counts),
                historical_round9_f1=hw2.confusion_metrics(*old_counts.sum(0))['f1'],
                paired_historical_round9_difference_95=paired(old_counts, counts),
                maximum_fold_fit_minus_held=max(fold['fitting']['f1'] - fold['held_out']['f1'] for fold in report['folds']),
                selected_epochs=[fold['selected_epochs'] for fold in report['folds']])
            row['supports_adoption_this_split'] = (p != .15 and row['difference_from_kernel'] > .003
                and row['paired_kernel_difference_95'][0] > 0 and row['paired_dropout_difference_95'][0] > 0
                and row['paired_historical_round9_difference_95'][0] > 0
                and row['maximum_fold_fit_minus_held'] < .10)
            rows.append(row); allreports[name] = report; allcounts[name] = counts
            print(json.dumps(dict(verified=name, held_f1=row['held_out']['f1'],
                                   max_gap=row['maximum_fold_fit_minus_held'])), flush=True)
    assert verified == 2800 and restored_fitting == 11200 and len(checked) == 20
    assert rng_checks > 0
    for row in rows:
        row['supports_adoption_both_splits'] = all(r['supports_adoption_this_split'] for r in rows
                                                   if r['probability'] == row['probability'])
    result = dict(passed=True, experiments=rows,
        adopt_candidate=any(row['supports_adoption_both_splits'] for row in rows),
        held_predictions_restored=verified, fitting_predictions_restored=restored_fitting,
        reused_fit_only_encoders_verified=len(checked), checkpoint_count=40,
        matched_sampling_signatures_verified=rng_checks, identical_initialization_verified=True,
        initial_heads_preserve_teacher_verified=True, dropout_disabled_at_evaluation_verified=True,
        prediction_inputs_stripped_of_labels_verified=True, fitting_only_teacher_and_normalization_verified=True,
        prior_round10_sources_and_checkpoints_unchanged=True, official_test_loaded=False,
        official_test_evaluation_rounds=4, source_sha256={p: precise.sha(ROOT / p) for p in
            ['dropout_v11.py', 'scripts/check_round11.py', 'scripts/run_round11.py']},
        checkpoint_sha256={p.relative_to(OUT).as_posix(): precise.sha(p) for p in sorted(OUT.glob('dropout_*/fold_*.pt'))},
        input_protocol_sha256=precise.sha(OUT / 'input_protocol.json'),
        limitations='This ablation changes only the weak-pretrained width CNN head, not dropout inside an AE or convolutional encoder. All AEs and synthetic pretraining remain fixed. Real validation images have been reused during development. Image bootstrap ignores fold dependence and adaptive configuration selection. Small fitting-held gaps do not prove the absence of overfitting. No new official Test score.')
    assert len(result['checkpoint_sha256']) == 40
    hw2.write_json(OUT / 'verification.json', result)
    figures(rows)
    print(json.dumps(dict(passed=True, adopt=result['adopt_candidate'], restored_predictions=verified,
                          matched_rng_checks=rng_checks)), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4): main()

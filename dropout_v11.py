"""Matched dropout ablation on the fold-specific weak-pretrained width CNN.

The existing synthetic bank and twenty round-nine encoders are read-only.
Dropout has a separate random stream, so minibatch order and input augmentation
are identical across probabilities, including p=0. No official Test is loaded.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits
import torch
from torch import nn
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import bottleneck_hw2 as diag
import roi_hw2 as roi
import roi_residual_hw2 as old
import round4_hw2 as v4
import refine_v7 as previous
import synthetic_v8 as precise
import weak_synthetic_v9 as synthetic
import weak_transfer_v9 as transfer

OUT = hw2.RESULTS / 'optimization_v11'
PROBABILITIES = (0., .15, .30, .50)
SEEDS = (20261006, 20261016)
CONFIG = dict(transfer.CONFIG)
VARIANT = 'weak_finetune'
ADOPTION = dict(minimum_difference_from_kernel=.003,
                maximum_fold_fit_minus_held=.10,
                require_both_split_seeds=True,
                require_paired_lower_bound_above_zero=True)
DEPENDENCIES = ['hw2.py', 'optimize_hw2.py', 'multiscale_hw2.py',
                'bottleneck_hw2.py', 'roi_hw2.py', 'roi_residual_hw2.py',
                'round4_hw2.py', 'refine_v7.py', 'synthetic_v8.py',
                'weak_synthetic_v9.py', 'weak_transfer_v9.py',
                'scripts/check_round7.py', 'scripts/check_round9.py']


def name(probability, seed):
    return f'dropout_{round(probability * 100):02d}' + ('' if seed == SEEDS[0] else '_repeat')


def prepare():
    """Freeze the comparison protocol before examining any new results."""
    path = OUT / 'input_protocol.json'
    if path.exists():
        protocol = v2.read(path)
        assert protocol['source_sha256'] == precise.sha(__file__)
        return protocol
    prior = v2.read(synthetic.OUT / 'verification.json')
    assert prior['passed'] and prior['fold_encoders_verified'] == 20
    for source, digest in prior['source_sha256'].items():
        assert precise.sha(hw2.ROOT / source) == digest
    checkpoints = {key: precise.sha(synthetic.OUT / key)
                   for key, digest in prior['checkpoint_sha256'].items()
                   if precise.sha(synthetic.OUT / key) == digest}
    assert len(checkpoints) == 20
    protocol = dict(source_sha256=precise.sha(__file__),
        dependency_sha256={p: precise.sha(hw2.ROOT / p) for p in DEPENDENCIES},
        checkpoint_sha256=checkpoints, checkpoint_root='results/optimization_v9',
        probabilities=list(PROBABILITIES), seeds=list(SEEDS), config=CONFIG,
        variant=VARIANT, adoption=ADOPTION, official_test_loaded=False,
        folds=5, inner_validation_fraction=.25, matched_random_input_stream=True,
        prior_verification_sha256=precise.sha(synthetic.OUT / 'verification.json'),
        description='Only head dropout probability varies. Same fixed AEs, synthetic encoders, real image groups, teacher, initialization, optimizer, augmentation, epoch selection including zero, and bounded width correction. Dropout-only RNG is isolated from minibatch and augmentation RNG. Adaptive reuse of the real validation pool remains; these are not official Test scores.')
    hw2.write_json(path, protocol)
    return protocol


def isolated_forward(model, x, features, base, seed):
    """Forward-only randomness must not change the input sampling stream."""
    devices = [x.device.index or 0] if x.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        return model(x, features, base)


def rng_bytes(device):
    state = torch.cuda.get_rng_state(device) if device.type == 'cuda' else torch.get_rng_state()
    return state.cpu().numpy().tobytes()


def train(data, manifest, entries, truth, indices, config, seed, checkpoint, validation=None):
    hw2.seed_everything(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base, assignments = old.cross_fitted_teacher(entries, manifest, indices)
    models = multi.fit(entries, indices, diag.BASE)
    if config['epochs'] == 0:
        return None, models, [], 0, assignments
    ix = roi.patch_indices(manifest, indices)
    model = transfer.TransferHead(config, VARIANT, checkpoint).to(device)
    with torch.no_grad():
        model.mean.copy_(torch.tensor(data['features'][ix].mean(0), device=device))
        model.std.copy_(torch.tensor(np.maximum(data['features'][ix].std(0), .0001), device=device))
    arrays = {k: torch.tensor(data[k][ix], device=device)
              for k in ('patches', 'masks', 'features', 'axes', 'scales')}
    base = torch.tensor(base[ix], device=device)
    optimizer = torch.optim.AdamW([
        {'params': model.head.parameters(), 'lr': config['learning_rate']},
        {'params': model.encoder.parameters(), 'lr': config['encoder_learning_rate']}],
        weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, config.get('schedule_epochs', config['epochs']), eta_min=5e-5)
    best = -1.; best_epoch = 0; best_state = None; history = []
    if validation is not None:
        _, metric = previous.evaluate(None, data, manifest, entries, truth, validation, models, device)
        best = metric['f1']; history.append(dict(epoch=0, inner_f1=best))
    for epoch in range(1, config['epochs'] + 1):
        model.train(); total = 0.; signature = hashlib.sha256()
        for batch, current in enumerate(torch.randperm(len(ix), device=device).split(config['batch_size'])):
            signature.update(current.cpu().numpy().tobytes())
            signature.update(rng_bytes(device))
            x, y, p = old.augment(arrays['patches'][current], arrays['masks'][current], base[current])
            value, delta = isolated_forward(model, x, arrays['features'][current], p,
                                            117100 + seed + epoch * 1000 + batch)
            loss = previous.objective(value, y, arrays['axes'][current], arrays['scales'][current], delta, config)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            total += float(loss.detach()) * len(current)
        scheduler.step()
        if epoch % 10 == 0 or epoch == config['epochs']:
            row = dict(epoch=epoch, fitting_objective=total / len(ix),
                       sampling_sha256=signature.hexdigest())
            if validation is not None:
                _, metric = previous.evaluate(model, data, manifest, entries, truth, validation, models, device)
                row['inner_f1'] = metric['f1']
                if metric['f1'] > best:
                    best = metric['f1']; best_epoch = epoch
                    best_state = copy.deepcopy(model.state_dict())
            history.append(row)
        if epoch % 100 == 0:
            print(json.dumps(dict(dropout=config['dropout'], epoch=epoch, selected_epoch_so_far=best_epoch)), flush=True)
        if validation is not None and epoch >= 100 and epoch - best_epoch >= config['patience']:
            break
    if validation is not None:
        if best_state is not None: model.load_state_dict(best_state)
        else: model = None
    return model, models, history, best_epoch, assignments


def validate(probability, seed, loaded):
    protocol = prepare()
    entries, manifest, data, truth = loaded
    labels = np.array([e['defective'] for e in entries])
    config = {**CONFIG, 'dropout': probability}
    directory = OUT / name(probability, seed); directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'validation.json').exists():
        prior = v2.read(directory / 'validation.json')
        if len(prior['folds']) == 5 and prior['source_sha256'] == precise.sha(__file__):
            print('Completed comparison protected: ' + directory.name, flush=True)
            return
        raise RuntimeError('Incomplete run exists; preserve it before retrying.')
    report = dict(config=config, variant=VARIANT, fold_seed=seed, probability=probability,
                  source_sha256=precise.sha(__file__), input_protocol_sha256=precise.sha(OUT / 'input_protocol.json'),
                  official_test_loaded=False, protocol=protocol['description'], folds=[])
    for fold, (fit, held) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(entries, labels)):
        a, b = train_test_split(fit, test_size=.25, random_state=6200 + fold, stratify=labels[fit])
        pretrain = synthetic.OUT / f'encoders_{seed}' / f'fold_{fold}'
        inner = pretrain / 'inner_encoder.pt'; outer = pretrain / 'outer_encoder.pt'
        for checkpoint in (inner, outer):
            assert precise.sha(checkpoint) == protocol['checkpoint_sha256'][checkpoint.relative_to(synthetic.OUT).as_posix()]
        model, _, history, epochs, innerassign = train(data, manifest, entries, truth, a, config, 9100 + fold, inner, b)
        del model; torch.cuda.empty_cache()
        model, models, fithistory, _, assignments = train(data, manifest, entries, truth, fit,
            {**config, 'epochs': epochs, 'schedule_epochs': config['epochs']}, 9100 + fold, outer)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        counts, metric = previous.evaluate(model, data, manifest, entries, truth, held, models, device)
        _, fitting = previous.evaluate(model, data, manifest, entries, truth, fit, models, device)
        row = dict(fold=fold, fitting_indices=fit.tolist(), held_out_indices=held.tolist(),
            inner_fitting_indices=a.tolist(), inner_validation_indices=b.tolist(), selected_epochs=epochs,
            inner_history=history, fitting_history=fithistory, teacher_cross_fitting=assignments,
            inner_teacher_cross_fitting=innerassign, held_out_counts=counts.tolist(), held_out=metric, fitting=fitting,
            inner_pretraining_checkpoint=inner.relative_to(synthetic.OUT).as_posix(),
            outer_pretraining_checkpoint=outer.relative_to(synthetic.OUT).as_posix(),
            inner_pretraining_sha256=precise.sha(inner), outer_pretraining_sha256=precise.sha(outer))
        report['folds'].append(row)
        report['out_of_fold'] = hw2.confusion_metrics(*np.sum([np.sum(f['held_out_counts'], 0) for f in report['folds']], 0))
        torch.save(dict(state_dict=model.cpu().state_dict() if model is not None else None,
            config=config, variant=VARIANT, pretraining_checkpoint=row['outer_pretraining_checkpoint'],
            teacher=[v4.export(m, 'classifier' if i == 1 else 'regression') for i, m in enumerate(models)]),
            directory / f'fold_{fold}.pt')
        hw2.write_json(directory / 'validation.json', report)
        print(json.dumps(dict(dropout=probability, seed=seed, fold=fold, epochs=epochs,
                              held=metric['f1'], fit=fitting['f1'], pooled=report['out_of_fold']['f1'])), flush=True)
        del model; torch.cuda.empty_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'validate'])
    parser.add_argument('--seed', type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument('--probability', type=float, choices=PROBABILITIES)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        prepare()
        if args.command == 'validate':
            loaded = previous.load(CONFIG['size'])
            for probability in PROBABILITIES if args.probability is None else [args.probability]:
                validate(probability, args.seed, loaded)

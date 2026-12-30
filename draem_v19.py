"""Paired grayscale intervention on the frozen round18 Perlin/ellipse arm.

The old RGB seed42 trajectory is reused without changing its files. The primary
candidate is fixed to gray, with checkpoint/rule/threshold selected inner-only.
"""
from __future__ import annotations
import argparse, hashlib, time
import draem_v18 as parent
import numpy as np
import torch
import hw2, optimize_hw2 as v2
from sklearn.model_selection import StratifiedKFold, train_test_split

base = parent.base
ROOT = parent.ROOT
OUT = ROOT / 'results/optimization_v19'
ARMS = ['rgb', 'gray']
EPOCHS = parent.EPOCHS
SOURCES = ['draem_v19.py', 'scripts/check_round19.py', 'scripts/run_round19.py', 'qa/preflight_draem19.py']
CONFIG = dict(parent.CONFIG,
    synthetic='Frozen round18 perlin_ellipse draws; RGB versus post-augmentation BGR luminance replicated into three channels',
    intervention='After all color augmentations and blending, BGR2GRAY within synthetic support only; clean pixels, support and ellipse targets unchanged',
    primary='Fixed gray arm; inner-only epoch + raw/ellipse + threshold selection',
    reference='Reuse independently restored round18 perlin_ellipse seed42; train a matched RGB control only if seed123 replication is triggered')


class ColorDataset(parent.MatchedDataset):
    def __init__(self, records, arm, seed, length=25600, offset=0):
        assert arm in ARMS
        super().__init__(records, 'perlin_ellipse', seed, length, offset)
        self.color_arm = arm

    def __getitem__(self, index):
        item = super().__getitem__(index)
        original = np.ascontiguousarray(item['augmented_image'])
        assert np.array_equal(item['image'][0], item['image'][1])
        assert np.array_equal(item['image'][1], item['image'][2])
        if self.color_arm == 'gray':
            gray = parent.cv2.cvtColor(original.transpose(1, 2, 0), parent.cv2.COLOR_BGR2GRAY)
            converted = np.repeat(gray[None], 3, axis=0)
            support = item['support'][0].astype(bool)
            converted[:, ~support] = item['image'][:, ~support]
            # Independent linear luminance expression; no extra random draw.
            expected = .114 * original[0] + .587 * original[1] + .299 * original[2]
            assert np.allclose(converted[0, support], expected[support], atol=2e-7, rtol=0)
            assert np.array_equal(converted[0], converted[1]) and np.array_equal(converted[1], converted[2])
            item['augmented_image'] = np.ascontiguousarray(converted)
        item['reference_rgb_image'] = original
        return item


def directory(arm, seed):
    if arm == 'rgb' and seed == 42:
        return parent.directory('perlin_ellipse', 42)
    return OUT / arm / f'seed{seed}'


def prepare():
    prior = parent.prepare()
    path = OUT / 'input_protocol.json'
    if path.exists():
        p = v2.read(path)
        assert p['config'] == CONFIG
        for n, digest in {**p['source_sha256'], **p['dependency_sha256']}.items():
            assert base.sha(ROOT / n) == digest, n
        for n, digest in p['rgb_reference_sha256'].items():
            assert base.sha(parent.OUT / n) == digest, n
        return p
    verified = v2.read(parent.OUT / 'verification.json')
    assert verified['passed'] and not verified['adopt_candidate']
    references = ['input_protocol.json', 'verification.json', 'perlin_ellipse/seed42/history.json',
                  'perlin_ellipse/seed42/normal_reconstruction.json', 'perlin_ellipse/seed42/synthetic_diagnosis.json']
    references += [f'perlin_ellipse/seed42/epoch{e}{suffix}' for e in EPOCHS for suffix in ['.pt', '_table.json']]
    p = dict(config=CONFIG, arms=ARMS, adoption=base.ADOPTION,
        source_sha256={n: base.sha(ROOT / n) for n in SOURCES},
        dependency_sha256={**prior['dependency_sha256'], **prior['source_sha256']},
        rgb_reference_sha256={n: base.sha(parent.OUT / n) for n in references},
        official_source_manifest=prior['official_source_manifest'], dtd_manifest_sha256=prior['dtd_manifest_sha256'],
        source_cache_sha256=prior['source_cache_sha256'], training_images=prior['training_images'], validation_images=prior['validation_images'],
        original_ae_sha256=prior['original_ae_sha256'], prior_unet_sha256=prior['prior_unet_sha256'], baseline_sha256=prior['baseline_sha256'],
        budget=dict(epochs=100, steps_per_trajectory=3200, draws_per_trajectory=25600, checkpoint_epochs=EPOCHS),
        real_defect_gradient_training=False, primary_arm='gray', official_test_loaded=False, official_test_evaluation_rounds=4,
        replication='If fixed gray seed42 passes all original AE gain/CI/gap/normal-FP gates, train gray and matching RGB seed123, then require gray to pass again.',
        limitations='Exploratory validation-reused intervention chosen after round18. Primary target/simulator fixed from previous results, not independently confirmed. Luminance projection removes chroma but also changes texture channels; gains cannot prove the RGB model used color shortcuts. All folds share one normal-only trajectory and the two partitions overlap. Bootstrap excludes adaptive history. Weak ellipses are not true crack masks. 100x32 is not a 700-epoch reproduction.')
    OUT.mkdir(parents=True, exist_ok=True)
    hw2.write_json(path, p)
    return p


@torch.inference_mode()
def synthetic_diagnosis(r, s, seed, arm, splits):
    r.eval(); s.eval(); rows = []
    for name, records in [('train_normal', splits['train_normal']), ('held_normal', splits['validation_normal'])]:
        dataset = ColorDataset(records, arm, seed, length=64, offset=1000000)
        counts = np.zeros(4, np.int64); mse = []; digest = hashlib.sha256()
        for start in range(0, 64, 8):
            batch = [dataset[i] for i in range(start, start + 8)]
            a = torch.from_numpy(np.stack([x['augmented_image'] for x in batch])).cuda()
            clean = torch.from_numpy(np.stack([x['image'] for x in batch])).cuda()
            rec = r(a); p = s(torch.cat([rec, a], 1)).softmax(1)[:, 1].cpu().numpy()
            for prob, item in zip(p, batch):
                mask = item['anomaly_mask'][0].astype(bool)
                counts += v2.direct_metrics(prob >= .5, mask); digest.update(mask.tobytes())
            mse.extend((rec - clean).square().mean((1, 2, 3)).cpu().numpy())
        rows.append(dict(group=name, metrics=hw2.confusion_metrics(*counts), reconstruction_mse=float(np.mean(mse)), mask_sha256=digest.hexdigest(), samples=64))
    assert rows[0]['mask_sha256'] == rows[1]['mask_sha256']
    return dict(epoch=100, threshold=.5, groups=rows, fit_minus_held_f1=rows[0]['metrics']['f1']-rows[1]['metrics']['f1'],
        no_model_selection=True, not_real_homework_f1=True, limitations='Same DTD sources and simulator as training; only held normal textures, not new anomaly categories.')


def training(arm, seed):
    assert not (arm == 'rgb' and seed == 42), 'Use frozen RGB reference, never overwrite it.'
    protocol = prepare(); dest = directory(arm, seed); dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'history.json').exists():
        return
    assert not (dest / 'progress.json').exists(), 'Interrupted run requires an explicit reviewed restart.'
    splits = v2.read(hw2.RESULTS / 'splits.json'); train = splits['train_normal']; val = splits['validation_normal'] + splits['validation_defective']
    truth = np.load(v2.CACHE / 'truth.npy', mmap_mode='r'); r, s = base.models(seed); initial = base.parameter_digest(r, s)
    reference = v2.read(directory('rgb', seed) / 'history.json') if (directory('rgb', seed) / 'history.json').exists() else None
    if reference is not None:
        assert initial == reference['initial_parameters_sha256']
    optimizer = torch.optim.Adam([*r.parameters(), *s.parameters()], lr=.0001)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, [80, 90], gamma=.2)
    loader = parent.DataLoader(ColorDataset(train, arm, seed), batch_size=8, num_workers=4, persistent_workers=True,
        worker_init_fn=base.worker_seed, generator=torch.Generator().manual_seed(seed+987), pin_memory=True)
    ssim = base.SSIM(); focal = base.FocalLoss(); history = []
    common = hashlib.sha256(); inputs = hashlib.sha256(); targets = hashlib.sha256(); rgb = hashlib.sha256()
    totals = np.zeros(3); start = time.time()
    for step, batch in enumerate(loader, 1):
        assert batch['idx'].min() >= 0 and batch['idx'].max() < 800
        common.update(batch['common_signature'].numpy().tobytes()); inputs.update(batch['augmented_image'].numpy().tobytes())
        targets.update(batch['anomaly_mask'].numpy().tobytes()); rgb.update(batch['reference_rgb_image'].numpy().tobytes())
        clean = batch['image'].cuda(non_blocking=True); aug = batch['augmented_image'].cuda(non_blocking=True); mask = batch['anomaly_mask'].cuda(non_blocking=True)
        r.train(); s.train(); optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            rec = r(aug); logits = s(torch.cat([rec, aug], 1))
        losses = [parent.F.mse_loss(rec.float(), clean), ssim(rec.float(), clean), focal(logits.float().softmax(1), mask)]
        loss = sum(losses); assert torch.isfinite(loss); loss.backward(); optimizer.step()
        totals += np.array([float(x.detach()) for x in losses])
        if step % 32:
            continue
        epoch = step // 32; scheduler.step()
        row = dict(epoch=epoch, losses=(totals/32).tolist(), common_sampling_sha256=common.hexdigest(), input_sha256=inputs.hexdigest(), target_sha256=targets.hexdigest(), reference_rgb_input_sha256=rgb.hexdigest())
        if reference is not None:
            ref = reference['history'][epoch-1]
            assert row['common_sampling_sha256'] == ref['common_sampling_sha256']
            assert row['target_sha256'] == ref['target_sha256']
            assert row['reference_rgb_input_sha256'] == ref['input_sha256']
        if epoch % 10 == 0:
            prob, mse = base.probabilities(r, s, val); table = base.counts_table(prob, truth)
            saved = base.state(r, s); saved.update(epoch=epoch, seed=seed, arm=arm, initial_parameters_sha256=initial, config=CONFIG,
                source_sha256=base.sha(__file__), input_protocol_sha256=base.sha(OUT/'input_protocol.json'), training_images=protocol['training_images'],
                common_sampling_sha256=common.hexdigest(), input_sha256=inputs.hexdigest(), target_sha256=targets.hexdigest(), reference_rgb_input_sha256=rgb.hexdigest())
            checkpoint = dest / f'epoch{epoch}.pt'; torch.save(saved, checkpoint); del saved
            np.save(dest / f'epoch{epoch}_prob.npy', prob)
            hw2.write_json(dest / f'epoch{epoch}_table.json', dict(epoch=epoch, seed=seed, arm=arm, candidates=table,
                probability_sha256=hashlib.sha256(prob.tobytes()).hexdigest(), normal_validation_mse=mse[:200].tolist(), checkpoint_sha256=base.sha(checkpoint), source_sha256=base.sha(__file__)))
            row['normal_validation_mse'] = float(mse[:200].mean()); del prob
        history.append(row); totals[:] = 0
        hw2.write_json(dest/'progress.json', dict(arm=arm, seed=seed, epochs_finished=epoch, gradient_steps=step, history=history))
        if epoch % 5 == 0:
            print(dict(arm=arm, seed=seed, epoch=epoch, losses=row['losses'], seconds=round(time.time()-start, 1)), flush=True)
    assert step == 3200
    fit = parent.normal_mse(r, train); held = parent.normal_mse(r, splits['validation_normal'])
    hw2.write_json(dest/'normal_reconstruction.json', dict(epoch=100, train_mse=fit.tolist(), held_mse=held.tolist(), train_mean=float(fit.mean()), held_mean=float(held.mean()), relative_gap=float(held.mean()/fit.mean()-1)))
    hw2.write_json(dest/'synthetic_diagnosis.json', synthetic_diagnosis(r, s, seed, arm, splits))
    final = base.parameter_digest(r, s); assert final != initial
    hw2.write_json(dest/'history.json', dict(arm=arm, seed=seed, epochs=100, gradient_steps=3200, initial_parameters_sha256=initial,
        final_parameters_sha256=final, history=history, source_sha256=base.sha(__file__), official_test_loaded=False))
    del r, s, optimizer, loader; torch.cuda.empty_cache()


def tables_for(seed):
    return [dict(v2.read(directory(arm, seed)/f'epoch{e}_table.json'), arm=arm) for arm in ARMS for e in EPOCHS]


def validate(seed):
    tables = tables_for(seed); labels = np.r_[np.zeros(200, int), np.ones(150, int)]
    for fs in base.FOLD_SEEDS:
        pooled = {n: np.zeros((350, 4), np.int64) for n in ARMS}; folds = []
        for fold, (fit, held) in enumerate(StratifiedKFold(5, shuffle=True, random_state=fs).split(np.arange(350), labels)):
            a, b = train_test_split(fit, test_size=.25, random_state=fs+fold, stratify=labels[fit]); selections = {}
            for arm in ARMS:
                choices = []
                for t in tables:
                    if t['arm'] != arm:
                        continue
                    for row in t['candidates']:
                        c = np.array(row['counts']); choices.append(dict(arm=arm, epoch=t['epoch'], candidate=row['candidate'], f1=hw2.confusion_metrics(*c[b].sum(0))['f1']))
                best = max(choices, key=lambda x: x['f1']); t = next(t for t in tables if t['arm']==arm and t['epoch']==best['epoch'])
                c = np.array(next(r for r in t['candidates'] if r['candidate']==best['candidate'])['counts'])
                selections[arm] = dict(**best, inner_candidate_scores=choices, inner_counts=c[b].tolist(), fitting_counts=c[fit].tolist(), held_out_counts=c[held].tolist(),
                    fitting=hw2.confusion_metrics(*c[fit].sum(0)), held_out=hw2.confusion_metrics(*c[held].sum(0)), checkpoint_sha256=t['checkpoint_sha256'])
                pooled[arm][held] = c[held]
            folds.append(dict(fold=fold, fitting_indices=fit.tolist(), held_out_indices=held.tolist(), inner_fitting_indices=a.tolist(), inner_validation_indices=b.tolist(), selections=selections))
        report = dict(training_seed=seed, fold_seed=fs, folds=folds, primary_arm='gray', out_of_fold={n: hw2.confusion_metrics(*c.sum(0)) for n, c in pooled.items()}, source_sha256=base.sha(__file__), official_test_loaded=False)
        hw2.write_json(OUT/f'validation_seed{seed}_{fs}.json', report)
        print(dict(seed=seed, fold_seed=fs, f1={n: m['f1'] for n, m in report['out_of_fold'].items()}), flush=True)


def summarize(seed):
    from scripts.check_round7 import paired
    rows = []
    for fs in base.FOLD_SEEDS:
        report = v2.read(OUT/f'validation_seed{seed}_{fs}.json'); prior = v2.read(base.old.prior.OUT/'baseline'/f'validation_{fs}.json')
        baseline = np.zeros((350, 4), np.int64)
        for f in prior['folds']:
            baseline[f['held_out_indices']] = f['held_out_counts']
        counts = {arm: np.zeros_like(baseline) for arm in ARMS}
        for arm in ARMS:
            for f in report['folds']:
                counts[arm][f['held_out_indices']] = f['selections'][arm]['held_out_counts']
        for arm, c in counts.items():
            metrics = hw2.confusion_metrics(*c.sum(0)); bm = hw2.confusion_metrics(*baseline.sum(0))
            rows.append(dict(arm=arm, training_seed=seed, fold_seed=fs, held_out=metrics, baseline_f1=bm['f1'], difference=metrics['f1']-bm['f1'],
                paired_baseline_difference_95=paired(baseline, c), maximum_calibration_minus_held=max(f['selections'][arm]['fitting']['f1']-f['selections'][arm]['held_out']['f1'] for f in report['folds']),
                normal_false_images=int((c[:200,1]>0).sum()), baseline_normal_false_images=int((baseline[:200,1]>0).sum()),
                selections=[{k: f['selections'][arm][k] for k in ['arm','epoch','candidate']} for f in report['folds']]))
        rows[-1]['rgb_difference'] = rows[-1]['held_out']['f1'] - rows[-2]['held_out']['f1']
        rows[-1]['paired_rgb_difference_95'] = paired(counts['rgb'], counts['gray'])
    return rows


def gate(seed):
    rows = summarize(seed); primary = [x for x in rows if x['arm']=='gray']
    return all(x['difference']>.003 and x['paired_baseline_difference_95'][0]>0 and x['maximum_calibration_minus_held']<.10 and x['normal_false_images']<=x['baseline_normal_false_images'] for x in primary), rows


def run():
    prepare(); training('gray', 42); validate(42); repeat, rows = gate(42)
    hw2.write_json(OUT/'repeat_gate.json', dict(repeat_seed123=repeat, primary_arm='gray', rows=rows, adoption=base.ADOPTION, official_test_loaded=False))
    if repeat:
        training('rgb', 123); training('gray', 123); validate(123)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('command', choices=['prepare','run']); args=parser.parse_args()
    base.install_test_guard(); torch.set_num_threads(4); parent.cv2.setNumThreads(1)
    prepare() if args.command=='prepare' else run()

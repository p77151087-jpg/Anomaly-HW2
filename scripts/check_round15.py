"""Restore U-Net optimizations, audit inner selection and the robustness gate."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import hashlib
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hw2
import optimize_hw2 as v2
import unet_v14 as old
import unet_opt_v15 as new
from scripts.check_round14 import counts,image_metrics
from scripts.check_round7 import paired


def plots(rows):
    variants=['ae_geometry','old_unet','recalibrated_full','matched_tiles','full_precision_s42']
    names=['AE geometry','Old U-Net','New threshold','256 tiles','Full train s42']
    if any(r['variant']=='full_precision_s123' for r in rows):variants.append('full_precision_s123');names.append('Full train s123')
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),sharey=True)
    for ax,seed in zip(axes,new.FOLD_SEEDS):
        records=[next(r for r in rows if r['variant']==v and r['fold_seed']==seed) for v in variants];x=np.arange(len(records))
        ax.bar(x-.18,[r['pooled_fitting']['f1'] for r in records],.36,label='Fitting',color='#AAB7C4')
        ax.bar(x+.18,[r['held_out']['f1'] for r in records],.36,label='Held-out',color='#356B92')
        ax.set_xticks(x,names,rotation=22,ha='right',fontsize=8);ax.set_title(f'Fold seed {seed}');ax.set_ylim(0,1)
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    axes[0].set_ylabel('Pooled pixel F1');axes[1].legend(loc='lower left',fontsize=8)
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round15_unet.png',dpi=180);plt.close(fig)
    r=v2.read(new.OUT/'full_precision_s42/validation_20261006.json');history=r['folds'][0]['inner_history']
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.2))
    axes[0].plot([h['epoch'] for h in history],[h['training_objective'] for h in history],'o-',color='#356B92')
    axes[0].set_ylabel('New training objective');axes[0].set_title('Full-image train, seed42, fold0')
    axes[1].plot([h['epoch'] for h in history],[h['inner_f1'] for h in history],'o-',color='#356B92')
    axes[1].axvline(r['folds'][0]['selected_epochs'],color='#999999',ls='--',label='Selected epoch')
    axes[1].set_ylabel('Inner pixel F1');axes[1].set_title('Epoch and threshold selected inside fold');axes[1].legend(fontsize=8)
    for ax in axes:ax.set_xlabel('Epoch');ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round15_learning.png',dpi=180);plt.close(fig)


def diagnostic(val):
    r=v2.read(old.OUT/'original_ae/validation_20261006.json');f=r['folds'][0]
    fit=f['fitting_indices'];ix=[i for i in fit if i<200][:3]+[i for i in fit if i>=200][:3]
    m,s=new.restore(old.OUT/f['outer_checkpoint'])
    a=new.probabilities(m,val,ix,'full');b=new.probabilities(m,val,ix,'tiles');difference=np.abs(a-b)
    result=dict(fitting_indices=ix,mean_absolute_probability_difference=float(difference.mean()),
        percentile95_absolute_difference=float(np.quantile(difference,.95)),maximum_difference=float(difference.max()),
        labels_not_used=True,limitation='Changing crop size changes padding, context and group normalization statistics together; this is not an isolated GN causal test.')
    del m;torch.cuda.empty_cache();return result


def main():
    new.install_test_guard();p=new.prepare();hw2.seed_everything()
    for path,d in p['dependency_sha256'].items():assert new.sha(ROOT/path)==d
    for path,d in p['previous_checkpoint_sha256'].items():assert new.sha(old.OUT/path)==d
    assert new.sha(old.OUT/'verification.json')==p['previous_verification_sha256']
    for path,d in p['input_cache_sha256'].items():assert new.sha(old.CACHE/path)==d
    for path,d in p['fixed_ae_checkpoint_sha256'].items():assert new.sha(hw2.RESULTS/path)==d
    val,extra,truth,labels=old.load();previous=v2.read(old.OUT/'verification.json');rows=[];old_counts={};baseline_counts={}
    for path,d in previous['evidence_sha256'].items():assert new.sha(old.OUT/path)==d
    old_protocol=v2.read(old.OUT/'input_protocol.json')
    for path,d in old_protocol['source_cache_sha256'].items():assert new.sha(v2.CACHE/path)==d
    for seed in new.FOLD_SEEDS:
        r=v2.read(old.OUT/'original_ae'/f'validation_{seed}.json')
        assert new.sha(old.OUT/'original_ae'/f'validation_{seed}.json')==p['prior_validation_sha256'][str(seed)]
        old_counts[seed]=counts(r)
        basepath=old.prior.OUT/'baseline'/f'validation_{seed}.json'
        assert new.sha(basepath)==old_protocol['baseline_sha256'][str(seed)]
        base=v2.read(basepath);baseline_counts[seed]=counts(base)
        for variant,report in [('old_unet',r),('ae_geometry',base)]:
            c=counts(report)
            rows.append(dict(variant=variant,fold_seed=seed,held_out=report['out_of_fold'],
                pooled_fitting=hw2.confusion_metrics(*np.sum([np.sum(f['fitting_counts'],0) for f in report['folds']],0)),
                maximum_fold_fit_minus_held=max(f['fitting']['f1']-f['held_out']['f1'] for f in report['folds']),image_metrics_separate=image_metrics(c)))
    gate=v2.read(new.OUT/'robustness_gate.json');expected=[]
    for seed in new.FOLD_SEEDS:
        r=v2.read(new.OUT/'full_precision_s42'/f'validation_{seed}.json')
        expected.append(dict(fold_seed=seed,gain_over_old_unet=r['out_of_fold']['f1']-hw2.confusion_metrics(*old_counts[seed].sum(0))['f1'],maximum_fold_fit_minus_held=max(f['fitting']['f1']-f['held_out']['f1'] for f in r['folds'])))
    repeat=all(r['gain_over_old_unet']>.02 and r['maximum_fold_fit_minus_held']<.10 for r in expected)
    assert gate['records']==expected and gate['repeat_training_seed123']==repeat and gate['predeclared_gate']==new.ROBUSTNESS_GATE
    variants=list(new.INFERENCE_VARIANTS)+['full_precision_s42']+(['full_precision_s123'] if repeat else [])
    assert repeat or not (new.OUT/'full_precision_s123').exists()
    checkpoint_hashes={};held_total=fit_total=inner_total=0;inner_threshold_tables_verified=0
    diagnostic_result=diagnostic(val)
    for variant in variants:
        inherited=variant in new.INFERENCE_VARIANTS;method='tiles' if variant=='matched_tiles' else 'full'
        for seed in new.FOLD_SEEDS:
            r=v2.read(new.OUT/variant/f'validation_{seed}.json');c=counts(r)
            assert r['source_sha256']==p['source_sha256'] and r['input_protocol_sha256']==new.sha(new.OUT/'input_protocol.json')
            assert not r['official_test_loaded']
            reference=v2.read(old.OUT/'original_ae'/f'validation_{seed}.json')
            folds=list(StratifiedKFold(5,shuffle=True,random_state=seed).split(np.arange(350),labels))
            for f,oldf,(fit,held) in zip(r['folds'],reference['folds'],folds):
                a,b=train_test_split(fit,test_size=.25,random_state=seed+f['fold'],stratify=labels[fit])
                assert f['fitting_indices']==fit.tolist() and f['held_out_indices']==held.tolist()
                assert f['inner_fitting_indices']==a.tolist() and f['inner_validation_indices']==b.tolist()
                assert set(a).isdisjoint(b) and set(a)|set(b)==set(fit) and set(fit).isdisjoint(held)
                if inherited:
                    assert f['inner_checkpoint']==oldf['inner_checkpoint'] and f['outer_checkpoint']==oldf['outer_checkpoint']
                    assert f['selected_epochs']==oldf['selected_epochs'] and f['inference_method']==method
                    chosen=max(f['inner_candidates'],key=lambda v:v['f1'])
                    assert f['selection']==dict(epoch=f['selected_epochs'],threshold=chosen['threshold'],f1=chosen['f1'])
                else:
                    candidates=[dict(epoch=h['epoch'],threshold=m['threshold'],f1=m['f1']) for h in f['inner_history'] for m in h['inner_candidates']]
                    assert max(candidates,key=lambda v:v['f1'])==f['selection'];assert f['selected_epochs']==f['selection']['epoch']
                    assert f['threshold']==f['selection']['threshold'] and r['config']==new.CONFIG
                for key,indices,inner in [('inner_checkpoint',a,b),('outer_checkpoint',fit,None)]:
                    path=(old.OUT if inherited else new.OUT)/f[key];model,s=new.restore(path)
                    assert s['training_indices']==indices.tolist() and s['inner_validation_indices']==(None if inner is None else inner.tolist())
                    assert all(torch.isfinite(t).all() for t in model.state_dict().values()) and not any(m.training for m in model.modules())
                    mean,std,normal=old.normalization(indices,4);assert s['normalization_indices']==normal and set(normal).isdisjoint(held)
                    assert np.array_equal(model.mean.cpu().numpy().ravel(),np.array(mean,np.float32))
                    assert np.array_equal(model.std.cpu().numpy().ravel(),np.array(std,np.float32))
                    assert sum(t.numel() for t in model.parameters())==122537
                    if not inherited:
                        assert s['config']==new.CONFIG and s['source_sha256']==p['source_sha256'] and s['training_seed']==r['training_seed']
                        checkpoint_hashes[f[key]]=new.sha(path)
                        initial,_,digest=new.initialization(indices,r['training_seed']);assert digest==s['initial_parameters_sha256'];del initial
                        if r['training_seed']==42:
                            legacy=torch.load(old.OUT/oldf[key],map_location='cpu',weights_only=False)
                            assert s['initial_parameters_sha256']==legacy['initial_parameters_sha256']
                    if inner is not None:
                        thresholds=new.THRESHOLDS if inherited else [f['threshold']]
                        got=new.measured(model,val,truth,b,thresholds,method)
                        if inherited:
                            _,metrics=new.best_threshold(got);assert metrics==f['inner_candidates'];inner_threshold_tables_verified+=1
                        assert hw2.confusion_metrics(*got[f['threshold']].sum(0))['f1']==f['selection']['f1'];inner_total+=len(b)
                    else:
                        if not inherited:assert s['epochs_trained']==f['selected_epochs'] and s['selection'] is None
                        for ix,key2,metric in [(fit,'fitting_counts','fitting'),(held,'held_out_counts','held_out')]:
                            got=new.measured(model,val,truth,ix,[f['threshold']],method)[f['threshold']]
                            assert np.array_equal(got,f[key2]) and hw2.confusion_metrics(*got.sum(0))==f[metric]
                        held_total+=len(held);fit_total+=len(fit)
                    del model;torch.cuda.empty_cache()
                print(dict(restored=variant,seed=seed,fold=f['fold']),flush=True)
            before=hw2.confusion_metrics(*old_counts[seed].sum(0))['f1'];base=hw2.confusion_metrics(*baseline_counts[seed].sum(0))['f1']
            row=dict(variant=variant,fold_seed=seed,held_out=r['out_of_fold'],
                pooled_fitting=hw2.confusion_metrics(*np.sum([np.sum(f['fitting_counts'],0) for f in r['folds']],0)),
                maximum_fold_fit_minus_held=max(f['fitting']['f1']-f['held_out']['f1'] for f in r['folds']),
                difference_from_old_unet=r['out_of_fold']['f1']-before,paired_old_unet_difference_95=paired(old_counts[seed],c),
                difference_from_frozen_ae=r['out_of_fold']['f1']-base,paired_frozen_ae_difference_95=paired(baseline_counts[seed],c),
                image_metrics_separate=image_metrics(c),selected_epochs=[f['selected_epochs'] for f in r['folds']],thresholds=[f['threshold'] for f in r['folds']],
                new_neural_weights=not inherited,training_seed=r.get('training_seed',42))
            row['supports_improvement_over_old_unet']=(row['difference_from_old_unet']>.003 and row['paired_old_unet_difference_95'][0]>0 and row['maximum_fold_fit_minus_held']<.10)
            row['beats_frozen_ae_this_split']=(row['difference_from_frozen_ae']>.003 and row['paired_frozen_ae_difference_95'][0]>0 and row['maximum_fold_fit_minus_held']<.10)
            rows.append(row);print(dict(verified=variant,seed=seed,f1=row['held_out']['f1'],gain_over_old=row['difference_from_old_unet']),flush=True)
    groups=len(variants)*2
    assert held_total==groups*350 and fit_total==groups*1400 and inner_total==groups*350
    assert len(checkpoint_hashes)==(40 if repeat else 20) and inner_threshold_tables_verified==20
    for path,d in p['previous_checkpoint_sha256'].items():assert new.sha(old.OUT/path)==d
    for path,d in p['fixed_ae_checkpoint_sha256'].items():assert new.sha(hw2.RESULTS/path)==d
    adopt=repeat and all(r['beats_frozen_ae_this_split'] for r in rows if r['variant'].startswith('full_precision_'))
    improved=[v for v in variants if all(r['supports_improvement_over_old_unet'] for r in rows if r['variant']==v)]
    result=dict(passed=True,adopt_candidate=adopt,selected_variant='full_precision' if adopt else None,
        improved_unet_variants=improved,experiments=rows,robustness_seed123_performed=repeat,robustness_gate=gate,
        held_predictions_restored=held_total,fitting_predictions_restored=fit_total,inner_predictions_restored=inner_total,
        inherited_checkpoints_unchanged=40,new_checkpoint_count=len(checkpoint_hashes),checkpoint_sha256=checkpoint_hashes,
        source_sha256={p:new.sha(ROOT/p) for p in ['unet_opt_v15.py','scripts/check_round15.py','scripts/run_round15.py']},
        input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),
        evidence_sha256={p.relative_to(new.OUT).as_posix():new.sha(p) for p in sorted(new.OUT.rglob('*.json')) if p.name!='verification.json'},
        inner_only_threshold_epoch_selection_verified=True,fitting_only_normalization_verified=True,
        image_grouped_inner_outer_folds_verified=True,initialization_matches_old_unet_seed42=True,
        fixed_ae_checkpoints_unchanged=True,fp32_restored_counts_exact=True,inner_threshold_tables_verified=20,
        context_diagnostic_fitting_images=diagnostic_result,official_test_loaded=False,official_test_evaluation_rounds=4,
        limitations='Historically reused validation pool; not independent holdout. Frozen tile models inherited epochs previously chosen with full-image inference. Threshold-only versus tile comparison isolates inference policy but changes padding, context and GN statistics together. Full-image retraining changes input scale, loss, LR and training budget together, so no separate causal attribution. Seed42 initialization matches the old four-channel network. Seed123 repeat is conditional on a predeclared held-out improvement/gap gate; this does not remove adaptive experiment selection. Bootstrap ignores overlapping fitting folds and candidate selection. Loss definitions differ across rounds and cannot be compared numerically. No new official Test evaluation.')
    hw2.write_json(new.OUT/'verification.json',result);plots(rows)
    print(dict(passed=True,adopt=adopt,improved_unet_variants=improved),flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):main()

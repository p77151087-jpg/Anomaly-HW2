"""Restore dense U-Net predictions and verify image-grouped model selection."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import round3_hw2 as v3
import round4_hw2 as v4
import unet_v14 as new
from scripts.check_round7 import paired


def restore(path):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    model=new.SmallUNet(saved['channels'],saved['config']['width'],saved['config']['dropout']).cuda()
    model.load_state_dict(saved['state_dict']);model.eval()
    return model,saved


def counts(report):
    c=np.zeros((350,4),np.int64);seen=[]
    for f in report['folds']:
        c[f['held_out_indices']]=f['held_out_counts'];seen.extend(f['held_out_indices'])
    assert sorted(seen)==list(range(350))
    assert hw2.confusion_metrics(*c.sum(0))==report['out_of_fold']
    return c


def image_metrics(c):
    predicted=(c[:,0]+c[:,1])>0
    defective=np.r_[np.zeros(200,bool),np.ones(150,bool)]
    return hw2.confusion_metrics(int((predicted&defective).sum()),int((predicted&~defective).sum()),
        int((~predicted&defective).sum()),int((~predicted&~defective).sum()))


@torch.inference_mode()
def auxiliary_normal(model,extra,threshold):
    images=0;pixels=0
    for start in range(0,800,40):
        masks=new.infer(model,extra,list(range(start,min(start+40,800))),[threshold])[threshold]
        images+=int(masks.any((1,2)).sum());pixels+=int(masks.sum())
    return dict(images=800,false_positive_images=images,false_positive_rate=images/800,
                false_positive_pixels=pixels,mean_false_positive_pixels=pixels/800)


def verify_input_cache(protocol):
    saved=v2.read(new.OUT/'input_cache.json')
    assert saved['source_sha256']==protocol['source_sha256'] and not saved['official_test_loaded']
    assert saved['input_protocol_sha256']==new.sha(new.OUT/'input_protocol.json')
    for path,d in saved['sha256'].items():assert new.sha(new.CACHE/path)==d
    val,extra,truth,labels=new.load()
    original=np.load(v2.CACHE/'images.npy',mmap_mode='r')
    maps=[np.load(v2.CACHE/n,mmap_mode='r') for n in ['signed.npy','denoise_seed42.npy','denoise_seed123.npy']]
    for i in range(350):
        assert np.array_equal(val[i],np.stack([original[i],*(a[i] for a in maps)]).astype(np.float16))
    models=v3.load_models('ensemble',torch.device('cuda'))
    records=v2.read(hw2.RESULTS/'splits.json')['train_normal']
    maxerror=0.
    # Independently restore 16 auxiliary images at four separated cache locations.
    for start in [0,264,528,796]:
        x,_=hw2.load_arrays(records[start:start+4],512);tensor=torch.from_numpy(x).cuda()
        with torch.inference_mode():
            measured=np.stack([x[:,0],*[(m(tensor)-tensor)[:,0].cpu().numpy() for m in models.values()]],1)
        error=float(np.max(np.abs(measured.astype(np.float16).astype(np.float32)-extra[start:start+4].astype(np.float32))))
        maxerror=max(maxerror,error);assert error<=.0001
    del models;torch.cuda.empty_cache()
    # Verify every per-image moment used to normalize training inputs.
    for name,inputs in [('validation',val),('extra_normal',extra)]:
        moments=np.load(new.CACHE/f'{name}_moments.npy',mmap_mode='r')
        for i in range(len(inputs)):
            a=np.asarray(inputs[i],np.float64)
            assert np.array_equal(np.stack([a.sum((1,2)),(a*a).sum((1,2))],1),moments[i])
    return val,extra,truth,labels,maxerror


def plot(rows):
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),sharey=True)
    names=['baseline','original_only','original_ae'];labels=['Frozen AE + geometry','Original U-Net','Original + AE U-Net']
    for ax,seed in zip(axes,new.FOLD_SEEDS):
        records=[next(r for r in rows if r['variant']==n and r['fold_seed']==seed) for n in names]
        x=np.arange(3)
        ax.bar(x-.18,[r['pooled_fitting']['f1'] for r in records],.36,label='Fitting',color='#AAB7C4')
        ax.bar(x+.18,[r['held_out']['f1'] for r in records],.36,label='Held-out',color='#356B92')
        ax.set_xticks(x,labels,rotation=13,ha='right');ax.set_title(f'Fold seed {seed}')
        ax.set_ylim(0,1);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    axes[0].set_ylabel('Pooled pixel F1');axes[1].legend(loc='lower left')
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round14_unet.png',dpi=180);plt.close(fig)


def main():
    new.install_test_guard();p=new.prepare()
    for path,d in p['dependency_sha256'].items():assert new.sha(ROOT/path)==d
    for path,d in p['checkpoint_sha256'].items():assert new.sha(hw2.RESULTS/path)==d
    for path,d in p['source_cache_sha256'].items():assert new.sha(v2.CACHE/path)==d
    assert new.sha(new.prior.OUT/'verification.json')==p['prior_verification_sha256']
    val,extra,truth,labels,error=verify_input_cache(p)
    entries=v2.read(multi.OUT/'validation_components.json')
    config=v2.read(v4.OUT/'frozen_selection.json')['config']
    rows=[];baseline={};held_total=fit_total=inner_total=0;checkpoints={};common={};input_counts={}
    for seed in new.FOLD_SEEDS:
        path=new.prior.OUT/'baseline'/f'validation_{seed}.json'
        assert new.sha(path)==p['baseline_sha256'][str(seed)]
        report=v2.read(path);c=counts(report);baseline[seed]=c
        for f in report['folds']:
            allowed=set(f['fitting_indices']);sealed=[e if i in allowed else {} for i,e in enumerate(entries)]
            models=multi.fit(sealed,f['fitting_indices'],config)
            specs=[v4.export(m,'classifier' if i==1 else 'regression') for i,m in enumerate(models)]
            assert specs==f['models']
            got=np.asarray([v2.direct_metrics(multi.predict({'components':entries[i]['components']},v4.restore(specs),config),truth[i]) for i in f['held_out_indices']])
            assert np.array_equal(got,f['held_out_counts'])
        rows.append(dict(variant='baseline',fold_seed=seed,held_out=report['out_of_fold'],
            pooled_fitting=hw2.confusion_metrics(*np.sum([np.sum(f['fitting_counts'],0) for f in report['folds']],0)),
            maximum_fold_fit_minus_held=max(f['fitting']['f1']-f['held_out']['f1'] for f in report['folds']),
            image_metrics_separate=image_metrics(c),baseline_f1=report['out_of_fold']['f1'],difference_from_baseline=0.))
    for variant in new.VARIANTS:
        for seed in new.FOLD_SEEDS:
            report=v2.read(new.OUT/variant/f'validation_{seed}.json');c=counts(report);aux=[]
            input_counts[variant,seed]=c
            assert report['source_sha256']==p['source_sha256'] and report['config']==p['config']
            assert report['input_protocol_sha256']==new.sha(new.OUT/'input_protocol.json') and not report['official_test_loaded']
            folds=list(StratifiedKFold(5,shuffle=True,random_state=seed).split(np.arange(350),labels))
            for f,(fit,held) in zip(report['folds'],folds):
                assert f['fitting_indices']==fit.tolist() and f['held_out_indices']==held.tolist()
                a,b=train_test_split(fit,test_size=.25,random_state=seed+f['fold'],stratify=labels[fit])
                assert f['inner_fitting_indices']==a.tolist() and f['inner_validation_indices']==b.tolist()
                assert set(a).isdisjoint(b) and set(a)|set(b)==set(fit) and set(fit).isdisjoint(held)
                candidates=[dict(epoch=h['epoch'],threshold=m['threshold'],f1=m['f1']) for h in f['inner_history'] for m in h['inner_candidates']]
                assert max(candidates,key=lambda r:r['f1'])==f['selection']
                assert f['selected_epochs']==f['selection']['epoch'] and f['threshold']==f['selection']['threshold']
                for key,ix,inner in [('inner_checkpoint',a,b),('outer_checkpoint',fit,None)]:
                    path=new.OUT/f[key];model,saved=restore(path);checkpoints[f[key]]=new.sha(path)
                    assert saved['source_sha256']==p['source_sha256'] and saved['config']==p['config']
                    assert saved['channels']==p['channels'][variant]
                    assert sum(q.numel() for q in model.parameters())==p['parameter_counts'][variant]
                    assert all(torch.isfinite(q).all() for q in model.state_dict().values())
                    assert saved['input_protocol_sha256']==new.sha(new.OUT/'input_protocol.json')
                    assert saved['training_indices']==ix.tolist() and saved['auxiliary_normal_count']==800
                    assert saved['inner_validation_indices']==(None if inner is None else inner.tolist())
                    mean,std,normal=new.normalization(ix,saved['channels'])
                    assert saved['normalization_indices']==normal and set(normal).issubset(ix) and set(normal).isdisjoint(held)
                    assert np.array_equal(model.mean.cpu().numpy().ravel(),np.array(mean,np.float32))
                    assert np.array_equal(model.std.cpu().numpy().ravel(),np.array(std,np.float32))
                    histories={(r['epoch']):r['sampling_sha256'] for r in saved['history']}
                    stream=(seed,f['fold'],key)
                    if stream in common:
                        before=common[stream]
                        for epoch in histories.keys()&before.keys():assert histories[epoch]==before[epoch]
                    else:common[stream]=histories
                    # Rebuild the initialization independently and compare its digest.
                    initial,_=new.new_model(saved['channels'],ix)
                    parameters={k:v.detach().cpu() for k,v in initial.state_dict().items() if k not in ('mean','std')}
                    digest=new.hashlib.sha256(b''.join(parameters[k].numpy().tobytes() for k in sorted(parameters))).hexdigest()
                    assert digest==saved['initial_parameters_sha256'];del initial
                    assert not any(m.training for m in model.modules())
                    if inner is not None:
                        got=new.measured(model,val,truth,b,[f['threshold']])[f['threshold']]
                        assert hw2.confusion_metrics(*got.sum(0))['f1']==f['selection']['f1'];inner_total+=len(b)
                    else:
                        assert saved['epochs_trained']==f['selected_epochs'] and saved['selection'] is None
                        for indices,counts_key,metric_key in [(fit,'fitting_counts','fitting'),(held,'held_out_counts','held_out')]:
                            got=new.measured(model,val,truth,indices,[f['threshold']])[f['threshold']]
                            assert np.array_equal(got,f[counts_key]) and hw2.confusion_metrics(*got.sum(0))==f[metric_key]
                        aux.append(dict(fold=f['fold'],**auxiliary_normal(model,extra,f['threshold'])))
                        held_total+=len(held);fit_total+=len(fit)
                    del model;torch.cuda.empty_cache()
                print(dict(restored=variant,seed=seed,fold=f['fold']),flush=True)
            base=baseline[seed];reference=hw2.confusion_metrics(*base.sum(0))
            row=dict(variant=variant,fold_seed=seed,held_out=report['out_of_fold'],
                pooled_fitting=hw2.confusion_metrics(*np.sum([np.sum(f['fitting_counts'],0) for f in report['folds']],0)),
                maximum_fold_fit_minus_held=max(f['fitting']['f1']-f['held_out']['f1'] for f in report['folds']),
                baseline_f1=reference['f1'],difference_from_baseline=report['out_of_fold']['f1']-reference['f1'],
                paired_baseline_difference_95=paired(base,c),image_metrics_separate=image_metrics(c),
                selected_epochs=[f['selected_epochs'] for f in report['folds']],thresholds=[f['threshold'] for f in report['folds']],
                auxiliary_training_normal=aux)
            row['supports_adoption_this_split']=(row['difference_from_baseline']>.003 and row['paired_baseline_difference_95'][0]>0 and row['maximum_fold_fit_minus_held']<.10)
            rows.append(row);print(dict(verified=variant,seed=seed,f1=row['held_out']['f1'],gain=row['difference_from_baseline']),flush=True)
    candidates=[v for v in new.VARIANTS if all(r['supports_adoption_this_split'] for r in rows if r['variant']==v)]
    selected=max(candidates,key=lambda v:np.mean([r['held_out']['f1'] for r in rows if r['variant']==v])) if candidates else None
    assert held_total==1400 and fit_total==5600 and inner_total==1400 and len(checkpoints)==40
    for path,d in p['checkpoint_sha256'].items():assert new.sha(hw2.RESULTS/path)==d
    input_comparison=[]
    for seed in new.FOLD_SEEDS:
        a,b=input_counts['original_only',seed],input_counts['original_ae',seed]
        x,y=hw2.confusion_metrics(*a.sum(0))['f1'],hw2.confusion_metrics(*b.sum(0))['f1']
        input_comparison.append(dict(fold_seed=seed,original_only_f1=x,original_ae_f1=y,
            difference_from_original_only=y-x,paired_difference_95=paired(a,b),
            fully_matched_initialization=False))
    result=dict(passed=True,adopt_candidate=bool(candidates),selected_variant=selected,experiments=rows,
        input_ablation_comparisons=input_comparison,
        held_predictions_restored=held_total,fitting_predictions_restored=fit_total,inner_predictions_restored=inner_total,
        auxiliary_training_normal_predictions=16000,checkpoint_count=len(checkpoints),checkpoint_sha256=checkpoints,
        validation_input_images_verified=350,normalization_moments_verified=1150,auxiliary_ae_inputs_spot_checked=16,
        maximum_auxiliary_residual_difference=error,matched_input_sampling_verified=True,inner_only_selection_verified=True,
        image_grouped_inner_outer_folds_verified=True,fitting_only_normalization_verified=True,
        fixed_ae_checkpoints_unchanged=True,fp32_restored_counts_exact=True,official_test_loaded=False,official_test_evaluation_rounds=4,
        source_sha256={p:new.sha(ROOT/p) for p in ['unet_v14.py','scripts/check_round14.py','scripts/run_round14.py']},
        input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),
        evidence_sha256={p.relative_to(new.OUT).as_posix():new.sha(p) for p in sorted(new.OUT.rglob('*.json')) if p.name!='verification.json'},
        limitations='This is supervised weak-ellipse segmentation, not a purely unsupervised AE method. One fixed network family, loss, training seed and bounded 40-epoch budget; patch-to-full-image inference can differ. The two input ablations have different first-layer shapes; the same seed does not match their remaining initial weights, so residual-specific gains are not isolated from initialization. Inner and outer retraining within each ablation do use identical initialization. Inner selection excludes each outer held image, but the same validation pool and AE/model design were reused historically. Image bootstrap ignores overlapping fitting folds and adaptive experiment selection. Two fold seeds are not two independent datasets or initialization seeds. A failed candidate does not prove all U-Nets fail. No new official Test evaluation.')
    hw2.write_json(new.OUT/'verification.json',result);plot(rows)
    print(dict(passed=True,adopt=result['adopt_candidate'],selected_variant=selected),flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):main()

"""Restore fixed-weight TTA outputs and audit held-out geometry predictions."""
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
import round3_hw2 as v3
import round4_hw2 as v4
import tta_v13 as new
from scripts.check_round7 import paired


def exported(models): return [v4.export(m, 'classifier' if i == 1 else 'regression') for i,m in enumerate(models)]


def stored_counts(report):
    result = np.zeros((350, 4), np.int64); seen = []
    for fold in report['folds']:
        ix = fold['held_out_indices']; seen.extend(ix); result[ix] = fold['held_out_counts']
    assert sorted(seen) == list(range(350))
    assert hw2.confusion_metrics(*result.sum(0)) == report['out_of_fold']
    return result


def normal_rows(report, variant):
    lookup = {(r['model'],r['aggregation'],r['split']):r for r in report['records']}
    rows = []
    for model in new.MODEL_NAMES:
        agg = 'identity' if variant == 'baseline' or (variant == 'd4_denoisers_mean' and model == 'compact_fullres') else 'd4_mean' if variant == 'd4_denoisers_mean' else variant
        a,b = lookup[model,agg,'training'],lookup[model,agg,'validation']
        rows.append(dict(model=model, aggregation=agg, training_mse=a['mse'], validation_mse=b['mse'],
                         mse_gap_ratio=(b['mse']-a['mse'])/a['mse']))
    return rows


@torch.inference_mode()
def restore_residuals(protocol):
    hw2.seed_everything(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models=v3.load_models('ensemble',device)
    images=np.load(v2.CACHE/'images.npy',mmap_mode='r')
    arrays={(agg,name):np.load(new.CACHE/agg/f'{name}.npy',mmap_mode='r') for agg in new.AGGREGATIONS for name in new.MODEL_NAMES}
    fresh={key:np.empty(images.shape,np.float32) for key in arrays}; maximum={key:0. for key in arrays}
    for start in range(0,350,4):
        x=torch.from_numpy(np.array(images[start:start+4,None])).to(device)
        for name,model in models.items():
            measured=new.infer(model,x)
            for agg in new.AGGREGATIONS:
                got=measured[agg][:,0].cpu().numpy();saved=arrays[agg,name][start:start+len(x)]
                maximum[agg,name]=max(maximum[agg,name],float(np.max(np.abs(got-saved))))
                assert np.allclose(got,saved,atol=1e-4,rtol=0)
                fresh[agg,name][start:start+len(x)]=got
        if start%80==0:print('Restored TTA residual images',min(start+4,350),flush=True)
    del models;torch.cuda.empty_cache()
    return fresh,maximum


def fresh_sources(variant,fresh):
    if variant=='baseline':return [np.load(p,mmap_mode='r') for p in new.sources(variant)]
    if variant=='d4_denoisers_mean':return [np.load(v2.CACHE/'signed.npy',mmap_mode='r'),*[fresh['d4_mean',n] for n in new.MODEL_NAMES[1:]]]
    return [fresh[variant,n] for n in new.MODEL_NAMES]


@torch.inference_mode()
def restore_normal_metrics(report):
    hw2.seed_everything();device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models=v3.load_models('ensemble',device)
    records=v2.read(hw2.RESULTS/'splits.json')['train_normal']
    assert len(records)==800 and all(not r['defective'] and r['mask'] is None for r in records)
    training,_=hw2.load_arrays(records,512)
    validation=np.load(v2.CACHE/'images.npy',mmap_mode='r')[:200,None]
    lookup={(r['model'],r['aggregation'],r['split']):r for r in report['records']};verified=0
    for split,images in [('training',training),('validation',validation)]:
        totals={(name,agg):np.zeros(2,np.float64) for name in new.MODEL_NAMES for agg in ('identity',*new.AGGREGATIONS)}
        for start in range(0,len(images),4):
            x=torch.from_numpy(np.array(images[start:start+4])).to(device)
            for name,model in models.items():
                for agg,tensor in new.infer(model,x).items():
                    value=tensor.double();totals[name,agg]+=[float(value.square().sum()),float(value.abs().sum())]
            if start%200==0:print('Restored normal reconstruction',split,min(start+4,len(images)),flush=True)
        for (name,agg),total in totals.items():
            saved=lookup[name,agg,split]
            assert np.isclose(total[0]/images.size,saved['mse'],rtol=1e-6,atol=1e-10)
            assert np.isclose(total[1]/images.size,saved['mae'],rtol=1e-6,atol=1e-10)
            verified+=1
    del models;torch.cuda.empty_cache();assert verified==24
    return verified


def figure(rows):
    labels=['Original','4 flips mean','8 views mean','8 views median','DAEs 8 mean']
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for j,seed in enumerate(new.FOLD_SEEDS):
        selected=[r for r in rows if r['fold_seed']==seed];x=np.arange(len(selected))
        axes[j].plot(x,[r['held_out']['f1'] for r in selected],'o-',label='Held-out F1')
        axes[j].plot(x,[r['pooled_fitting']['f1'] for r in selected],'s--',label='Fitting F1')
        axes[j].set_xticks(x,labels,rotation=25,ha='right');axes[j].set_title(f'Fold seed {seed}')
        axes[j].set_ylabel('Pixel F1');axes[j].legend(fontsize=9);axes[j].grid(alpha=.2)
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round13_tta.png',dpi=180);plt.close(fig)


def main():
    protocol=new.prepare();new.install_test_guard()
    assert protocol['adoption']==new.ADOPTION and protocol['variants']==list(new.VARIANTS)
    assert protocol['fold_seeds']==list(new.FOLD_SEEDS) and protocol['neural_weights_fixed']
    assert protocol['views']==[list(v) for v in new.VIEWS] and protocol['flip_indices']==list(new.FLIP_INDICES)
    for path,digest in protocol['dependency_sha256'].items():assert new.sha(ROOT/path)==digest
    for path,digest in protocol['checkpoint_sha256'].items():assert new.sha(hw2.RESULTS/path)==digest
    for path,digest in protocol['validation_cache_sha256'].items():assert new.sha(v2.CACHE/path)==digest
    prior=v2.read(hw2.RESULTS/'optimization_v12/verification.json')
    assert new.sha(hw2.RESULTS/'optimization_v12/verification.json')==protocol['prior_verification_sha256']
    for path,digest in prior['source_sha256'].items():assert new.sha(ROOT/path)==digest
    for path,digest in prior['checkpoint_sha256'].items():assert new.sha(hw2.RESULTS/'optimization_v12'/path)==digest
    original=v2.read(multi.OUT/'validation_components.json')
    assert new.sha(multi.OUT/'validation_components.json')==protocol['original_components_sha256']
    cache=v2.read(new.OUT/'residual_cache.json');normal=v2.read(new.OUT/'normal_reconstruction.json')
    for report in [cache,normal]:
        assert report['source_sha256']==protocol['source_sha256'] and not report['official_test_loaded']
        assert report['input_protocol_sha256']==new.sha(new.OUT/'input_protocol.json')
    for path,digest in cache['signed_sha256'].items():assert new.sha(new.CACHE/path)==digest
    assert len(cache['signed_sha256'])==9 and len(normal['records'])==24
    assert all(r['images']==(800 if r['split']=='training' else 200) for r in normal['records'])
    # Verify the complete transform/inverse algebra with an asymmetric image.
    x=torch.arange(49,dtype=torch.float32).reshape(1,1,7,7)
    assert len({new.transform(x,v).numpy().tobytes() for v in new.VIEWS})==8
    for view in new.VIEWS:assert torch.equal(new.inverse(new.transform(x,view),view),x)
    fresh,maximum=restore_residuals(protocol)
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r');config=protocol['geometry_config']
    rows=[];held_total=0;fit_total=0;fresh_total=0;drift_total=0;maximum_f1_drift=0.;controls={}
    for variant in new.VARIANTS:
        directory=new.OUT/variant;entries=v2.read(directory/'validation_components.json')
        arrays=[np.load(p,mmap_mode='r') for p in new.sources(variant)]; restored_arrays=fresh_sources(variant,fresh)
        clean=[]
        for i,entry in enumerate(entries):
            assert entry['image']==original[i]['image'] and entry.get('label_geometry')==original[i].get('label_geometry')
            found,_=new.components(*(a[i] for a in arrays))
            serial=[{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in c.items()} for c in found]
            assert serial==entry['components']
            if all(np.array_equal(a[i],b[i]) for a,b in zip(arrays,restored_arrays)):clean.append({'components':entry['components']})
            else:
                found,_=new.components(*(a[i] for a in restored_arrays));clean.append({'components':found})
        reconstruction=normal_rows(normal,variant)
        for seed in new.FOLD_SEEDS:
            report=v2.read(directory/f'validation_{seed}.json');measured=stored_counts(report)
            assert report['source_sha256']==protocol['source_sha256'] and report['config']==config
            assert report['components_sha256']==new.sha(directory/'validation_components.json')
            assert report['input_protocol_sha256']==new.sha(new.OUT/'input_protocol.json') and not report['official_test_loaded']
            expected=list(StratifiedKFold(5,shuffle=True,random_state=seed).split(entries,[e['defective'] for e in entries]))
            fresh_counts=np.zeros((350,4),np.int64)
            for fold,(fit,held) in zip(report['folds'],expected):
                assert fold['fitting_indices']==fit.tolist() and fold['held_out_indices']==held.tolist()
                assert len(fit)==280 and len(held)==70 and set(fit).isdisjoint(held)
                allowed=set(fit);sealed=[e if i in allowed else {} for i,e in enumerate(entries)]
                assert exported(multi.fit(sealed,fit,config))==fold['models']
                models=v4.restore(fold['models'])
                for ix,key,metric in [(fit,'fitting_counts','fitting'),(held,'held_out_counts','held_out')]:
                    got=np.array([v2.direct_metrics(multi.predict({'components':entries[i]['components']},models,config),truth[i]) for i in ix])
                    assert np.array_equal(got,fold[key]) and hw2.confusion_metrics(*got.sum(0))==fold[metric]
                for i in held:
                    before=multi.predict({'components':entries[i]['components']},models,config);after=multi.predict(clean[i],models,config)
                    drift=int(np.count_nonzero(before!=after));assert drift<=2;drift_total+=drift
                    fresh_counts[i]=v2.direct_metrics(after,truth[i]);fresh_total+=1
                held_total+=len(held);fit_total+=len(fit)
            fresh_metric=hw2.confusion_metrics(*fresh_counts.sum(0));drift=abs(fresh_metric['f1']-report['out_of_fold']['f1'])
            assert drift<1e-5;maximum_f1_drift=max(maximum_f1_drift,drift)
            if variant=='baseline':controls[seed]=measured
            control=controls[seed];baseline=hw2.confusion_metrics(*control.sum(0))
            pooled=hw2.confusion_metrics(*np.sum([np.sum(f['fitting_counts'],0) for f in report['folds']],0))
            row=dict(variant=variant,fold_seed=seed,held_out=report['out_of_fold'],pooled_fitting=pooled,
                baseline_f1=baseline['f1'],difference_from_baseline=report['out_of_fold']['f1']-baseline['f1'],
                paired_baseline_difference_95=paired(control,measured),
                maximum_geometry_fit_minus_held=max(f['fitting']['f1']-f['held_out']['f1'] for f in report['folds']),
                normal_reconstruction=reconstruction, maximum_normal_mse_gap_ratio=max(r['mse_gap_ratio'] for r in reconstruction),
                normal_images_with_candidate=sum(bool(e['components']) for e in entries[:200]),
                defective_images_with_candidate=sum(bool(e['components']) for e in entries[200:]),
                raw_ensemble_pixel_f1=v2.read(directory/'raw_ensemble.json')['pixel_metrics']['f1'],
                fresh_residual_held_out=fresh_metric)
            row['supports_adoption_this_split']=(variant!='baseline' and row['difference_from_baseline']>.003
                and row['paired_baseline_difference_95'][0]>0 and row['maximum_geometry_fit_minus_held']<.10
                and row['maximum_normal_mse_gap_ratio']<.10)
            rows.append(row);print(dict(verified=variant,seed=seed,f1=row['held_out']['f1'],gain=row['difference_from_baseline']),flush=True)
    candidates=[v for v in new.VARIANTS if v!='baseline' and all(r['supports_adoption_this_split'] for r in rows if r['variant']==v)]
    selected=max(candidates,key=lambda v:np.mean([r['held_out']['f1'] for r in rows if r['variant']==v])) if candidates else None
    assert held_total==3500 and fit_total==14000 and fresh_total==3500
    del fresh,restored_arrays,clean
    normal_verified=restore_normal_metrics(normal)
    result=dict(passed=True,adopt_candidate=bool(candidates),selected_variant=selected,experiments=rows,
        held_predictions_restored=held_total,fitting_predictions_restored=fit_total,fresh_residual_held_predictions_restored=fresh_total,
        signed_residual_maps_restored=3150,maximum_residual_difference={f'{a}/{m}':v for (a,m),v in maximum.items()},
        held_mask_drift_pixels=drift_total,maximum_f1_drift=maximum_f1_drift,inverse_pixel_permutations_verified=True,
        normal_reconstruction_records_restored=normal_verified,normal_input_images_verified=1000,
        neural_checkpoint_hashes_unchanged=True,fitting_only_geometry_verified=True,component_only_inference_verified=True,
        official_test_loaded=False,official_test_evaluation_rounds=4,
        source_sha256={p:new.sha(ROOT/p) for p in ['tta_v13.py','scripts/check_round13.py','scripts/run_round13.py']},
        input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),
        evidence_sha256={p.relative_to(new.OUT).as_posix():new.sha(p) for p in sorted(new.OUT.rglob('*.json')) if p.name!='verification.json'},
        limitations='No neural weights were trained; TTA changes inference. All geometry models use fitting-fold weak labels only, but the frozen geometry policy and these validation images were used in earlier development. Image bootstrap ignores fold dependence and adaptive candidate selection. Normal reconstruction gaps do not prove absence of segmentation overfitting. Four/eight-view inference increases runtime. No new Test evaluation.')
    hw2.write_json(new.OUT/'verification.json',result);figure(rows)
    print(dict(passed=True,adopt=result['adopt_candidate'],selected_variant=selected),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()

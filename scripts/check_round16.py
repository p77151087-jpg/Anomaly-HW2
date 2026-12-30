"""Restore all frozen probability maps, inner choices, and ellipse metrics."""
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
import unet_v14 as old
import unet_opt_v15 as prior
import unet_ellipse_v16 as new
from scripts.check_round14 import counts,image_metrics
from scripts.check_round7 import paired


def dense_ellipse(parameters,scale,shape=(512,512)):
    """Independent full-image rasterization checks the optimized bounding box."""
    out=np.zeros(shape,bool)
    if parameters is None:return out
    cy,cx,a,b,theta=parameters;a*=scale[0];b*=scale[1]
    yy,xx=np.indices(shape,dtype=np.float64);xx-=cx;yy-=cy
    c,s=np.cos(theta),np.sin(theta)
    out=((xx*c+yy*s)/a)**2+((-xx*s+yy*c)/b)**2<=1
    border=new.CONFIG['border'];out[:border]=False;out[-border:]=False
    out[:,:border]=False;out[:,-border:]=False;return out


def preflight():
    tests=[]
    for params in [None,[250.,240.,30.,7.,0.],[80.4,492.2,38.5,4.7,.731],
                   [6.,6.,9.,2.,1.1],[250.,250.,.75,.75,.2]]:
        for scale in new.CONFIG['axis_scales']:
            y,x,m=new.ellipse_box(params,scale);optimized=np.zeros((512,512),bool)
            optimized[y:y+m.shape[0],x:x+m.shape[1]]=m
            assert np.array_equal(optimized,dense_ellipse(params,scale))
            target=dense_ellipse([251.,242.,25.,8.,.12],[1,1])
            assert np.array_equal(new.box_counts((y,x,m),target),v2.direct_metrics(optimized,target))
            tests.append((params,scale))
    truth=dense_ellipse([250.,240.,35.,9.,.4],[1,1]);prob=truth.astype(np.float32)*.8
    for family in new.FAMILIES:
        params=new.moment_parameters(prob,.5,'all',family)
        assert abs(params[0]-250)<.1 and abs(params[1]-240)<.1
        assert abs(params[2]-35)<.5 and abs(params[3]-9)<.5
        assert hw2.confusion_metrics(*v2.direct_metrics(dense_ellipse(params,[1,1]),truth))['f1']>.98
        assert new.moment_parameters(np.zeros((512,512),np.float32),.5,'all',family) is None
    assert len(new.candidates(new.FAMILIES[0]))==70 and len(new.candidates(new.FAMILIES[1]))==70
    return dict(passed=True,independent_dense_raster_cases=len(tests),bounded_counts_equal_full_masks=True,
                known_ellipse_moments_recovered=True,empty_prediction_stays_empty=True,
                family_candidate_counts=[70,70],primary_candidate_count=140)


def plot(rows,examples,val,truth):
    names=['ae_geometry',*new.VARIANTS]
    labels=['AE +\ngeometry','Plain\nU-Net','Binary\nmoments','Probability\nmoments','Inner-selected\nellipse']
    fig,axes=plt.subplots(1,2,figsize=(9,3.25),sharey=True)
    for ax,seed in zip(axes,new.FOLD_SEEDS):
        records=[next(r for r in rows if r['variant']==n and r['fold_seed']==seed) for n in names]
        x=np.arange(len(records));ax.bar(x-.18,[r['pooled_fitting']['f1'] for r in records],.36,label='Fitting',color='#AAB7C4')
        bars=ax.bar(x+.18,[r['held_out']['f1'] for r in records],.36,label='Held-out',color='#356B92')
        ax.bar_label(bars,labels=[f"{r['held_out']['f1']:.3f}" for r in records],fontsize=8,padding=2)
        ax.set_xticks(x,labels,fontsize=8);ax.set_title(f'Fold seed {seed}',fontsize=10)
        ax.set_ylim(0,1.03);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    axes[0].set_ylabel('Pooled pixel F1');axes[1].legend(loc='lower left',fontsize=8)
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round16_ellipse.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(len(new.EXAMPLE_INDICES),4,figsize=(8,9.8))
    for row,i in enumerate(new.EXAMPLE_INDICES):
        e=examples[i]
        for col,(name,a) in enumerate([('Original',val[i,0]),('Weak ellipse',truth[i]),
                                     ('Plain U-Net',e['plain_unet']),('Selected ellipse',e['ellipse_inner_selected'])]):
            axes[row,col].imshow(a,cmap='gray',vmin=0,vmax=1);axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
            if row==0:axes[row,col].set_title(name,fontsize=10)
            if col==0:axes[row,col].set_ylabel(f'Index {i}',fontsize=9)
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round16_examples.png',dpi=160);plt.close(fig)


def main():
    new.install_test_guard();hw2.seed_everything();p=new.prepare();fixtures=preflight()
    for name,d in p['dependency_sha256'].items():assert new.sha(ROOT/name)==d
    assert new.sha(prior.OUT/'verification.json')==p['previous_verification_sha256']
    for name,d in p['previous_checkpoint_sha256'].items():assert new.sha(hw2.RESULTS/name)==d
    for name,d in p['fixed_ae_checkpoint_sha256'].items():assert new.sha(hw2.RESULTS/name)==d
    for name,d in p['input_cache_sha256'].items():assert new.sha(old.CACHE/name)==d
    for name,d in p['source_cache_sha256'].items():assert new.sha(v2.CACHE/name)==d
    val,extra,truth,labels=old.load();rows=[];examples={};held_total=fit_total=inner_total=table_total=0
    checkpoint_hashes={};control_exact=0
    for seed in new.FOLD_SEEDS:
        r=v2.read(new.OUT/f'validation_{seed}.json')
        reference=v2.read(prior.OUT/'full_precision_s42'/f'validation_{seed}.json')
        assert new.sha(prior.OUT/'full_precision_s42'/f'validation_{seed}.json')==p['reference_sha256'][str(seed)]
        assert r['source_sha256']==p['source_sha256'] and r['input_protocol_sha256']==new.sha(new.OUT/'input_protocol.json')
        assert not r['official_test_loaded']
        basepath=old.prior.OUT/'baseline'/f'validation_{seed}.json'
        assert new.sha(basepath)==p['baseline_sha256'][str(seed)]
        baseline=v2.read(basepath);bc=counts(baseline);plain=counts(reference)
        rows.append(dict(variant='ae_geometry',fold_seed=seed,held_out=baseline['out_of_fold'],
            pooled_fitting=hw2.confusion_metrics(*np.sum([np.sum(f['fitting_counts'],0) for f in baseline['folds']],0)),
            maximum_fold_fit_minus_held=max(f['fitting']['f1']-f['held_out']['f1'] for f in baseline['folds']),
            image_metrics_separate=image_metrics(bc)))
        folds=list(StratifiedKFold(5,shuffle=True,random_state=seed).split(np.arange(350),labels))
        collected={n:np.zeros((350,4),np.int64) for n in new.VARIANTS};seen=[]
        for f,oldf,(fit,held) in zip(r['folds'],reference['folds'],folds):
            a,b=train_test_split(fit,test_size=.25,random_state=seed+f['fold'],stratify=labels[fit])
            for key in ['fold','fitting_indices','held_out_indices','inner_fitting_indices','inner_validation_indices',
                        'inner_checkpoint','outer_checkpoint','selected_epochs']:assert f[key]==oldf[key]
            assert f['fitting_indices']==fit.tolist() and f['held_out_indices']==held.tolist()
            assert f['inner_fitting_indices']==a.tolist() and f['inner_validation_indices']==b.tolist()
            assert set(a).isdisjoint(b) and set(a)|set(b)==set(fit) and set(fit).isdisjoint(held)
            probs={}
            for key,indices,inner in [('inner_checkpoint',a,b),('outer_checkpoint',fit,None)]:
                path=prior.OUT/f[key];model,state=prior.restore(path);checkpoint_hashes[f[key]]=new.sha(path)
                assert state['training_indices']==indices.tolist() and state['inner_validation_indices']==(None if inner is None else inner.tolist())
                assert state['config']==prior.CONFIG and state['training_seed']==42
                assert all(torch.isfinite(t).all() for t in model.state_dict().values()) and not any(m.training for m in model.modules())
                mean,std,normal=old.normalization(indices,4)
                assert state['normalization_indices']==normal and set(normal).isdisjoint(held)
                assert np.array_equal(model.mean.cpu().numpy().ravel(),np.array(mean,np.float32))
                assert np.array_equal(model.std.cpu().numpy().ravel(),np.array(std,np.float32))
                if inner is not None:probs['inner']=prior.probabilities(model,val,b)
                else:
                    assert state['epochs_trained']==f['selected_epochs']
                    probs['fitting']=prior.probabilities(model,val,fit);probs['held']=prior.probabilities(model,val,held)
                del model;torch.cuda.empty_cache()
            assert {k:new.probability_sha(v) for k,v in probs.items()}==f['probability_sha256']
            tables=new.inner_tables(probs['inner'],truth,b);assert tables==f['inner_tables'];chosen=new.selections(tables)
            table_total+=sum(len(t) for t in tables.values())
            for name,selected in chosen.items():
                v=f['variants'][name];assert v['selection']==selected['candidate'] and v['inner_metrics']==selected['metrics']
                inner_c=new.measured(probs['inner'],truth,b,v['selection']);assert np.array_equal(inner_c,selected['counts'])
                inner_total+=len(b)
                for key,indices,metric in [('fitting',fit,'fitting'),('held',held,'held_out')]:
                    c=new.measured(probs[key],truth,indices,v['selection'])
                    assert np.array_equal(c,v[f'{metric}_counts']) and hw2.confusion_metrics(*c.sum(0))==v[metric]
                    if name=='plain_unet':assert np.array_equal(c,oldf[f'{metric}_counts']);control_exact+=len(indices)
                    if name!='plain_unet':
                        # Entire selected-mask counts must also match independent dense rasterization.
                        for prob,i,entry in zip(probs[key],indices,c):
                            params=new.moment_parameters(prob,v['selection']['threshold'],v['selection']['component_policy'],v['selection']['family'])
                            dense=dense_ellipse(params,v['selection']['axis_scale'])
                            assert np.array_equal(v2.direct_metrics(dense,truth[i]),entry)
                    if key=='held':
                        collected[name][held]=c;held_total+=len(held)
                        if seed==new.FOLD_SEEDS[0] and name in ('plain_unet','ellipse_inner_selected'):
                            for prob,i in zip(probs[key],indices):
                                if int(i) in new.EXAMPLE_INDICES:examples.setdefault(int(i),{})[name]=new.prediction(prob,v['selection'])
                    else:fit_total+=len(fit)
            seen.extend(held);print(dict(restored_seed=seed,fold=f['fold'],inner_tables=147),flush=True)
        assert sorted(seen)==list(range(350))
        for name,c in collected.items():
            metric=hw2.confusion_metrics(*c.sum(0));assert metric==r['out_of_fold'][name]
            f1=metric['f1'];raw=reference['out_of_fold']['f1'];base=baseline['out_of_fold']['f1']
            row=dict(variant=name,fold_seed=seed,held_out=metric,
                pooled_fitting=hw2.confusion_metrics(*np.sum([np.sum(f['variants'][name]['fitting_counts'],0) for f in r['folds']],0)),
                maximum_fold_fit_minus_held=max(f['variants'][name]['fitting']['f1']-f['variants'][name]['held_out']['f1'] for f in r['folds']),
                image_metrics_separate=image_metrics(c),difference_from_plain_unet=f1-raw,
                paired_plain_unet_difference_95=paired(plain,c),difference_from_frozen_ae=f1-base,
                paired_frozen_ae_difference_95=paired(bc,c),
                selections=[f['variants'][name]['selection'] for f in r['folds']],
                selected_epochs=[f['selected_epochs'] for f in r['folds']])
            row['passes_unet_advance_gate']=(f1-raw>.003 and row['paired_plain_unet_difference_95'][0]>0
                and row['maximum_fold_fit_minus_held']<.10 and row['image_metrics_separate']['fp']<=image_metrics(plain)['fp'])
            rows.append(row);print(dict(verified=name,seed=seed,f1=f1,gap=row['maximum_fold_fit_minus_held']),flush=True)
    assert held_total==2800 and fit_total==11200 and inner_total==2800 and table_total==1470
    assert len(checkpoint_hashes)==20 and control_exact==3500
    for name,d in p['previous_checkpoint_sha256'].items():assert new.sha(hw2.RESULTS/name)==d
    for name,d in p['fixed_ae_checkpoint_sha256'].items():assert new.sha(hw2.RESULTS/name)==d
    primary=[r for r in rows if r['variant']=='ellipse_inner_selected']
    improved=all(r['difference_from_plain_unet']>.003 and r['paired_plain_unet_difference_95'][0]>0 for r in primary)
    advance=all(r['passes_unet_advance_gate'] for r in primary)
    result=dict(passed=True,adopt_candidate=False,selected_variant=None,
        primary_variant='ellipse_inner_selected',primary_improves_f1_both_splits=improved,
        primary_passes_unet_advance_gate=advance,experiments=rows,fixtures=fixtures,
        held_predictions_restored=held_total,fitting_predictions_restored=fit_total,inner_predictions_restored=inner_total,
        inner_candidate_tables_verified=table_total,inherited_unet_checkpoint_count=20,
        inherited_unet_checkpoint_sha256=checkpoint_hashes,all_60_prior_unet_checkpoint_hashes_unchanged=True,
        plain_control_counts_exact=control_exact,independent_dense_selected_masks_verified=10500,
        source_sha256=p['source_sha256'],input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),
        evidence_sha256={p.relative_to(new.OUT).as_posix():new.sha(p) for p in sorted(new.OUT.glob('*.json')) if p.name!='verification.json'},
        inner_only_geometry_selection_verified=True,image_grouped_inner_outer_folds_verified=True,
        fitting_only_normalization_verified=True,fixed_ae_checkpoints_unchanged=True,
        neural_training_performed=False,neural_seed_replication_performed=False,
        official_test_loaded=False,official_test_evaluation_rounds=4,
        limitations='Frozen seed42 U-Net only; epochs were previously selected with plain masks, not with ellipses. 140-candidate primary selection is inner-only, but validation images and experiment design have been historically reused. Two fold seeds share the same images and are not independent datasets or neural initializations. Paired image bootstrap does not account for overlapping training folds or adaptive experiment selection. Weak ellipses are coarse defect annotations, not true crack boundaries. Gap<.10 is a heuristic gate, not proof of no overfitting. No new Test evaluation or formal adoption; independent initialization required before formal adoption.')
    hw2.write_json(new.OUT/'verification.json',result);plot(rows,examples,val,truth)
    print(dict(passed=True,primary_improves_f1_both_splits=improved,primary_passes_unet_advance_gate=advance,adopt=False),flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):main()

"""Frozen U-Net probability maps with inner-selected moment ellipse projection.

Official Train only. No neural training, Test reads, or outer-label parameter
selection. The round-15 full-image seed-42 checkpoints are immutable controls.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import label
import torch
from threadpoolctl import threadpool_limits
import hw2
import optimize_hw2 as v2
import unet_v14 as old
import unet_opt_v15 as prior

OUT=hw2.RESULTS/'optimization_v16'
FOLD_SEEDS=old.FOLD_SEEDS
FAMILIES=('binary_moments','probability_moments')
VARIANTS=('plain_unet',*FAMILIES,'ellipse_inner_selected')
CONFIG=dict(thresholds=prior.THRESHOLDS,component_policies=['largest_mass','all'],
            axis_scales=[[.8,.8],[1.,1.],[1.2,1.2],[1.,.8],[1.,1.2]],
            minimum_semiaxis=.75,border=8,closing=3,minimum_area=12,
            moments='population covariance; semiaxes = 2 sqrt(eigenvalues)',
            largest_component='largest sum of original U-Net probabilities',
            training_seed=42,neural_weights_fixed=True,inference='full 512 FP32')
ADOPTION=dict(minimum_gain_each_split=.003,paired_95_lower_bound_above_zero=True,
              maximum_fold_fit_minus_held=.10,normal_false_images_not_above_plain=True,
              require_independent_training_seed_for_formal_adoption=True)
SOURCES=['unet_ellipse_v16.py','scripts/check_round16.py','scripts/run_round16.py']
DEPENDENCIES=['hw2.py','optimize_hw2.py','unet_v14.py','unet_opt_v15.py',
              'scripts/check_round14.py','scripts/check_round7.py']
EXAMPLE_INDICES=[0,3,200,225,300]


def sha(path):return old.sha(path)


def install_test_guard():
    root=(hw2.ROOT/'data/Class8/Test').resolve()
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,Path)):
            p=Path(args[0]).resolve()
            if p==root or root in p.parents:raise RuntimeError('Round 16 forbids official Test access.')
    sys.addaudithook(audit)


def candidates(family):
    return [dict(family=family,threshold=t,component_policy=policy,axis_scale=scale)
            for t in CONFIG['thresholds'] for policy in CONFIG['component_policies']
            for scale in CONFIG['axis_scales']]


def prepare():
    path=OUT/'input_protocol.json'
    if path.exists():
        p=v2.read(path)
        assert p['config']==CONFIG and p['adoption']==ADOPTION
        for name,d in p['source_sha256'].items():assert sha(hw2.ROOT/name)==d
        return p
    previous=v2.read(prior.OUT/'verification.json');assert previous['passed'] and not previous['adopt_candidate']
    p15=v2.read(prior.OUT/'input_protocol.json');p14=v2.read(old.OUT/'input_protocol.json')
    for name,d in previous['source_sha256'].items():assert sha(hw2.ROOT/name)==d
    checkpoints={f'optimization_v15/{n}':d for n,d in previous['checkpoint_sha256'].items()}
    checkpoints.update({f'optimization_v14/{n}':d for n,d in p15['previous_checkpoint_sha256'].items()})
    for name,d in checkpoints.items():assert sha(hw2.RESULTS/name)==d
    for name,d in p15['input_cache_sha256'].items():assert sha(old.CACHE/name)==d
    result=dict(source_sha256={n:sha(hw2.ROOT/n) for n in SOURCES},
        dependency_sha256={n:sha(hw2.ROOT/n) for n in DEPENDENCIES},
        previous_verification_sha256=sha(prior.OUT/'verification.json'),
        previous_checkpoint_sha256=checkpoints,fixed_ae_checkpoint_sha256=p15['fixed_ae_checkpoint_sha256'],
        input_cache_sha256=p15['input_cache_sha256'],source_cache_sha256=p14['source_cache_sha256'],
        reference_sha256={str(s):sha(prior.OUT/'full_precision_s42'/f'validation_{s}.json') for s in FOLD_SEEDS},
        baseline_sha256=p14['baseline_sha256'],config=CONFIG,adoption=ADOPTION,
        fold_seeds=list(FOLD_SEEDS),variants=list(VARIANTS),geometry_families=list(FAMILIES),
        candidates_each_geometry_family=70,candidates_primary_inner_selection=140,
        validation_images=p15['validation_images'],example_indices=EXAMPLE_INDICES,
        official_test_loaded=False,neural_training_performed=False,
        description='Reuse all 20 immutable round-15 full-image inner/outer U-Net checkpoints. Each inner checkpoint predicts its original 70-image inner validation split. Independently select the seven-threshold plain control, each 70-candidate ellipse family, and the primary 140-candidate combined ellipse policy. Transfer each choice to its untouched outer checkpoint. Fixed border8, closing3 and area12 precede moment fitting. Largest-mass or all retained components; binary or probability-weighted population moments; five fixed major/minor axis scales. No image identifiers, labels, teacher masks or Test data enter prediction. No neural retraining or seed replication. Same original-image folds, fit-only normalization and inherited epoch selections. Formal adoption also requires an independent neural initialization, not provided in this round. Historical validation reuse and adaptive experiment development remain limitations.')
    hw2.write_json(path,result);return result


def moment_parameters(probability,threshold,policy,family):
    """Return cy,cx,major,minor,theta from predicted pixels only, or None."""
    pred=old.postprocess(probability,threshold)
    if not pred.any():return None
    if policy=='largest_mass':
        components,n=label(pred)
        masses=np.bincount(components.ravel(),weights=probability.ravel(),minlength=n+1)
        masses[0]=-np.inf;pred=components==int(np.argmax(masses))
    else:assert policy=='all'
    y,x=np.nonzero(pred);points=np.column_stack((x,y)).astype(np.float64)
    weights=(np.asarray(probability[y,x],np.float64) if family=='probability_moments'
             else np.ones(len(points),np.float64))
    assert family in FAMILIES and np.isfinite(weights).all() and weights.sum()>0
    center=np.average(points,axis=0,weights=weights);delta=points-center
    covariance=(delta*weights[:,None]).T@delta/weights.sum()
    values,vectors=np.linalg.eigh(covariance);major=vectors[:,-1]
    axes=np.maximum(2*np.sqrt(np.maximum(values[::-1],0)),CONFIG['minimum_semiaxis'])
    return [float(center[1]),float(center[0]),float(axes[0]),float(axes[1]),
            float(np.arctan2(major[1],major[0]))]


def ellipse_box(parameters,scale,shape=(512,512)):
    """Rasterize only the bounded ellipse box; integer coordinates are pixel centers."""
    if parameters is None:return (0,0,np.zeros((0,0),bool))
    cy,cx,a,b,theta=parameters;a*=scale[0];b*=scale[1]
    u,v=np.cos(theta),np.sin(theta)
    dx=np.sqrt((a*u)**2+(b*v)**2);dy=np.sqrt((a*v)**2+(b*u)**2)
    border=CONFIG['border'];height,width=shape
    x0=max(border,int(np.floor(cx-dx))-1);x1=min(width-border,int(np.ceil(cx+dx))+2)
    y0=max(border,int(np.floor(cy-dy))-1);y1=min(height-border,int(np.ceil(cy+dy))+2)
    if x1<=x0 or y1<=y0:return (0,0,np.zeros((0,0),bool))
    yy,xx=np.ogrid[y0:y1,x0:x1];xx=xx-cx;yy=yy-cy
    mask=((xx*u+yy*v)/a)**2+((-xx*v+yy*u)/b)**2<=1
    return y0,x0,mask


def prediction(probability,candidate):
    if candidate['family']=='plain_unet':return old.postprocess(probability,candidate['threshold'])
    params=moment_parameters(probability,candidate['threshold'],candidate['component_policy'],candidate['family'])
    y,x,mask=ellipse_box(params,candidate['axis_scale'],probability.shape)
    result=np.zeros(probability.shape,bool);result[y:y+mask.shape[0],x:x+mask.shape[1]]=mask;return result


def box_counts(box,truth):
    y,x,mask=box;tp=int((mask&truth[y:y+mask.shape[0],x:x+mask.shape[1]]).sum())
    fp=int(mask.sum())-tp;fn=int(truth.sum())-tp
    return np.array([tp,fp,fn,int(truth.size)-tp-fp-fn],np.int64)


def inner_tables(probabilities,truth,indices):
    tables={}
    raw=[]
    for threshold in CONFIG['thresholds']:
        c=np.array([v2.direct_metrics(old.postprocess(p,threshold),truth[i]) for p,i in zip(probabilities,indices)])
        raw.append(dict(candidate=dict(family='plain_unet',threshold=threshold),counts=c.tolist(),
                        metrics=hw2.confusion_metrics(*c.sum(0))))
    tables['plain_unet']=raw
    for family in FAMILIES:
        parameters={(t,policy):[moment_parameters(p,t,policy,family) for p in probabilities]
                    for t in CONFIG['thresholds'] for policy in CONFIG['component_policies']}
        rows=[]
        for candidate in candidates(family):
            params=parameters[candidate['threshold'],candidate['component_policy']]
            c=np.array([box_counts(ellipse_box(a,candidate['axis_scale']),truth[i]) for a,i in zip(params,indices)])
            rows.append(dict(candidate=candidate,counts=c.tolist(),metrics=hw2.confusion_metrics(*c.sum(0))))
        tables[family]=rows
    return tables


def selections(tables):
    chosen={name:max(rows,key=lambda r:r['metrics']['f1']) for name,rows in tables.items()}
    chosen['ellipse_inner_selected']=max([r for family in FAMILIES for r in tables[family]],key=lambda r:r['metrics']['f1'])
    return chosen


def measured(probabilities,truth,indices,candidate):
    return np.array([v2.direct_metrics(prediction(p,candidate),truth[i]) for p,i in zip(probabilities,indices)])


def probability_sha(array):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def run():
    protocol=prepare();val,extra,truth,labels=old.load()
    for seed in FOLD_SEEDS:
        path=OUT/f'validation_{seed}.json'
        if path.exists():continue
        reference=v2.read(prior.OUT/'full_precision_s42'/f'validation_{seed}.json')
        result=dict(fold_seed=seed,input_protocol_sha256=sha(OUT/'input_protocol.json'),
                    source_sha256=protocol['source_sha256'],official_test_loaded=False,folds=[])
        for f in reference['folds']:
            inner=f['inner_validation_indices'];fit=f['fitting_indices'];held=f['held_out_indices']
            m,state=prior.restore(prior.OUT/f['inner_checkpoint'])
            inner_prob=prior.probabilities(m,val,inner);del m;torch.cuda.empty_cache()
            tables=inner_tables(inner_prob,truth,inner);chosen=selections(tables)
            assert chosen['plain_unet']['candidate']['threshold']==f['threshold']
            assert chosen['plain_unet']['metrics']['f1']==f['selection']['f1']
            m,state=prior.restore(prior.OUT/f['outer_checkpoint'])
            fit_prob=prior.probabilities(m,val,fit);held_prob=prior.probabilities(m,val,held)
            del m;torch.cuda.empty_cache()
            variants={}
            for name,selected in chosen.items():
                a=measured(fit_prob,truth,fit,selected['candidate']);b=measured(held_prob,truth,held,selected['candidate'])
                variants[name]=dict(selection=selected['candidate'],inner_metrics=selected['metrics'],
                    fitting_counts=a.tolist(),held_out_counts=b.tolist(),
                    fitting=hw2.confusion_metrics(*a.sum(0)),held_out=hw2.confusion_metrics(*b.sum(0)))
                if name=='plain_unet':
                    assert np.array_equal(a,f['fitting_counts']) and np.array_equal(b,f['held_out_counts'])
            fold={k:f[k] for k in ['fold','fitting_indices','held_out_indices','inner_fitting_indices',
                'inner_validation_indices','inner_checkpoint','outer_checkpoint','selected_epochs']}
            fold.update(inner_tables=tables,variants=variants,
                probability_sha256=dict(inner=probability_sha(inner_prob),fitting=probability_sha(fit_prob),held=probability_sha(held_prob)))
            result['folds'].append(fold)
            print(dict(seed=seed,fold=f['fold'],held_f1={n:r['held_out']['f1'] for n,r in variants.items()}),flush=True)
        result['out_of_fold']={name:hw2.confusion_metrics(*np.sum([np.sum(f['variants'][name]['held_out_counts'],0) for f in result['folds']],0)) for name in VARIANTS}
        hw2.write_json(path,result);print(dict(completed=seed,metrics=result['out_of_fold']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','run']);args=parser.parse_args()
    install_test_guard();hw2.seed_everything();torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.command=='prepare':prepare()
        else:run()

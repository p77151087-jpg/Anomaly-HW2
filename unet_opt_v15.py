"""Train-only U-Net optimization: inference calibration, matched tiles, full training."""
from __future__ import annotations
import argparse
import copy
import hashlib
from pathlib import Path
import sys
import time
import numpy as np
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F
import hw2
import optimize_hw2 as v2
import unet_v14 as old
from scripts.check_round7 import paired

OUT=hw2.RESULTS/'optimization_v15'
FOLD_SEEDS=old.FOLD_SEEDS
THRESHOLDS=[.20,.35,.50,.65,.80,.90,.95]
INFERENCE_VARIANTS=('recalibrated_full','matched_tiles')
CONFIG=dict(width=8,dropout=.10,batch_size=4,image_size=512,steps_per_epoch=16,
            maximum_epochs=80,evaluation_interval=10,patience_epochs=20,
            learning_rate=.0003,weight_decay=.001,positive_weight=5.,dice_weight=.5,
            dice_positive_images_only=True,thresholds=THRESHOLDS,
            augmentation='synchronized horizontal and vertical flips',
            precision='AMP float16 training; FP32 evaluation')
ADOPTION=dict(minimum_gain_over_frozen_ae_each_split=.003,paired_95_lower_bound_above_zero=True,
              maximum_fold_fit_minus_held=.10,require_training_seed_123_repeat=True,no_test_selection=True)
ROBUSTNESS_GATE=dict(minimum_gain_over_round14_unet_each_split=.02,
                     maximum_fold_fit_minus_held=.10)
DEPENDENCIES=['hw2.py','optimize_hw2.py','unet_v14.py','scripts/check_round14.py',
              'scripts/run_round14.py','scripts/check_round7.py']


def sha(path):return old.sha(path)


def install_test_guard():
    root=(hw2.ROOT/'data/Class8/Test').resolve()
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,Path)):
            p=Path(args[0]).resolve()
            if p==root or root in p.parents:raise RuntimeError('Round 15 forbids official Test image access.')
    sys.addaudithook(audit)


def prepare():
    path=OUT/'input_protocol.json'
    if path.exists():
        p=v2.read(path);assert p['source_sha256']==sha(__file__) and p['config']==CONFIG;return p
    verified=v2.read(old.OUT/'verification.json');assert verified['passed'] and not verified['adopt_candidate']
    for p,d in verified['source_sha256'].items():assert sha(hw2.ROOT/p)==d
    for p,d in verified['checkpoint_sha256'].items():assert sha(old.OUT/p)==d
    cache=v2.read(old.OUT/'input_cache.json')
    for p,d in cache['sha256'].items():assert sha(old.CACHE/p)==d
    previous=v2.read(old.OUT/'input_protocol.json')
    result=dict(source_sha256=sha(__file__),dependency_sha256={p:sha(hw2.ROOT/p) for p in DEPENDENCIES},
        previous_verification_sha256=sha(old.OUT/'verification.json'),previous_checkpoint_sha256=verified['checkpoint_sha256'],
        fixed_ae_checkpoint_sha256=previous['checkpoint_sha256'],input_cache_sha256=cache['sha256'],
        prior_validation_sha256={str(s):sha(old.OUT/'original_ae'/f'validation_{s}.json') for s in FOLD_SEEDS},
        fold_seeds=list(FOLD_SEEDS),inference_variants=list(INFERENCE_VARIANTS),config=CONFIG,thresholds=THRESHOLDS,
        tile_size=256,tile_stride=128,tile_weight='separable Hann, floor 0.05',tile_aggregation='probability mean',
        adoption=ADOPTION,robustness_gate=ROBUSTNESS_GATE,training_seeds=[42,123],
        validation_images=previous['validation_images'],extra_normal_images=previous['extra_normal_images'],
        official_test_loaded=False,ae_weights_fixed=True,
        description='Retain round-14 original+AE U-Net as measured control. Frozen full recalibration and 256 overlapping-tile inference reuse the identical old selected checkpoints and tune only seven thresholds on the old INNER holdout; outer models are untouched. Their epochs were originally selected using full-image inference. Separately train the same 122537-parameter four-channel U-Net with 512 full images, reduced LR .0003, positive weight5 and Dice over positive images only; BCE also covers normal images. Balanced whole-image batches and synchronized flips, fit-only normalization, inner-only epoch/threshold selection followed by retraining full fitting folds. Never use outer labels for thresholds or epochs. Seed123 repeats both split seeds only if seed42 improves old U-Net >.02 on both and fold fit-minus-held <.10. This gate controls compute, not final model selection; adoption must beat frozen AE+geometry on both split seeds and repeat successfully. These are combined exploratory changes, not independent causal ablations. Historically reused validation pool; no new Test evaluation.')
    hw2.write_json(path,result);return result


def restore(path):
    state=torch.load(path,map_location='cpu',weights_only=False)
    model=old.SmallUNet(state['channels'],state['config']['width'],state['config']['dropout']).cuda()
    model.load_state_dict(state['state_dict']);model.eval();return model,state


@torch.inference_mode()
def probabilities(model,inputs,indices,method='full'):
    model.eval();result=[]
    if method=='full':
        for start in range(0,len(indices),4):
            x=torch.from_numpy(np.array(inputs[indices[start:start+4],:4],np.float32)).cuda()
            result.extend(model(x).sigmoid()[:,0].cpu().numpy())
    else:
        assert method=='tiles'
        w=torch.hann_window(256,periodic=False,device='cuda').clamp(min=.05)
        weight=w[:,None]*w[None,:]
        positions=[(y,x) for y in (0,128,256) for x in (0,128,256)]
        for i in indices:
            image=torch.from_numpy(np.array(inputs[i,:4],np.float32)).cuda()
            patches=torch.stack([image[:,y:y+256,x:x+256] for y,x in positions])
            preds=torch.cat([model(part).sigmoid()[:,0] for part in patches.split(8)])
            total=torch.zeros((512,512),device='cuda');denom=torch.zeros_like(total)
            for (y,x),pred in zip(positions,preds):
                total[y:y+256,x:x+256]+=pred*weight;denom[y:y+256,x:x+256]+=weight
            assert bool((denom>0).all());result.append((total/denom).cpu().numpy())
    return np.stack(result)


def measured(model,inputs,truth,indices,thresholds,method='full'):
    prob=probabilities(model,inputs,indices,method)
    return {t:np.asarray([v2.direct_metrics(old.postprocess(p,t),truth[i]) for p,i in zip(prob,indices)]) for t in thresholds}


def best_threshold(counts):
    metrics=[dict(threshold=t,**hw2.confusion_metrics(*c.sum(0))) for t,c in counts.items()]
    return max(metrics,key=lambda r:r['f1']),metrics


def recalibrate(variant,seed,data):
    p=prepare();val,extra,truth,labels=data;directory=OUT/variant;directory.mkdir(parents=True,exist_ok=True)
    path=directory/f'validation_{seed}.json'
    if path.exists():return
    reference=v2.read(old.OUT/'original_ae'/f'validation_{seed}.json')
    report=dict(variant=variant,fold_seed=seed,source_sha256=sha(__file__),input_protocol_sha256=sha(OUT/'input_protocol.json'),official_test_loaded=False,folds=[])
    method='tiles' if variant=='matched_tiles' else 'full'
    for f in reference['folds']:
        model,state=restore(old.OUT/f['inner_checkpoint'])
        chosen,candidates=best_threshold(measured(model,val,truth,f['inner_validation_indices'],THRESHOLDS,method))
        del model;torch.cuda.empty_cache()
        model,state=restore(old.OUT/f['outer_checkpoint']);threshold=chosen['threshold']
        fit,held=f['fitting_indices'],f['held_out_indices']
        a=measured(model,val,truth,fit,[threshold],method)[threshold]
        b=measured(model,val,truth,held,[threshold],method)[threshold]
        report['folds'].append(dict(fold=f['fold'],fitting_indices=fit,held_out_indices=held,
            inner_fitting_indices=f['inner_fitting_indices'],inner_validation_indices=f['inner_validation_indices'],
            inner_candidates=candidates,selection=dict(epoch=f['selected_epochs'],threshold=threshold,f1=chosen['f1']),
            selected_epochs=f['selected_epochs'],threshold=threshold,inference_method=method,
            inner_checkpoint=f['inner_checkpoint'],outer_checkpoint=f['outer_checkpoint'],
            fitting_counts=a.tolist(),held_out_counts=b.tolist(),fitting=hw2.confusion_metrics(*a.sum(0)),held_out=hw2.confusion_metrics(*b.sum(0))))
        del model;torch.cuda.empty_cache();print(dict(variant=variant,seed=seed,fold=f['fold'],held_f1=report['folds'][-1]['held_out']['f1']),flush=True)
    finish(report,path)


def full_batch(val,extra,truth,indices,rng):
    positives=[i for i in indices if i>=200];negatives=[i for i in indices if i<200]
    xs=[];ys=[];signature=[]
    for j in range(CONFIG['batch_size']):
        if j%2==0:
            i=int(rng.choice(positives));source=val;target=truth[i];kind='validation'
        else:
            n=int(rng.integers(len(negatives)+800))
            i=negatives[n] if n<len(negatives) else n-len(negatives)
            source=val if n<len(negatives) else extra;target=truth[i] if source is val else None
            kind='validation' if source is val else 'extra'
        x=np.array(source[i,:4],np.float32);y=np.zeros((512,512),np.float32) if target is None else np.array(target,np.float32)
        fy,fx=bool(rng.integers(2)),bool(rng.integers(2))
        if fy:x=x[:,::-1];y=y[::-1]
        if fx:x=x[:,:,::-1];y=y[:,::-1]
        xs.append(np.ascontiguousarray(x));ys.append(np.ascontiguousarray(y));signature.append((kind,i,fy,fx))
    return torch.from_numpy(np.stack(xs)).cuda(),torch.from_numpy(np.stack(ys)[:,None]).cuda(),repr(signature).encode()


def loss(logits,target):
    z=logits.float();p=z.sigmoid()
    bce=F.binary_cross_entropy_with_logits(z,target,pos_weight=torch.tensor(CONFIG['positive_weight'],device=z.device))
    positive=target.sum((1,2,3))>0
    if positive.any():
        a,b=p[positive],target[positive]
        dice=(1-(2*(a*b).sum((1,2,3))+1)/(a.sum((1,2,3))+b.sum((1,2,3))+1)).mean()
    else:dice=z.sum()*0
    return (1-CONFIG['dice_weight'])*bce+CONFIG['dice_weight']*dice


def initialization(indices,seed):
    hw2.seed_everything(seed);model=old.SmallUNet(4,CONFIG['width'],CONFIG['dropout']).cuda()
    mean,std,normal=old.normalization(indices,4)
    model.mean.copy_(torch.tensor(mean,device='cuda').reshape(1,4,1,1));model.std.copy_(torch.tensor(std,device='cuda').reshape(1,4,1,1))
    weights={k:v.detach().cpu() for k,v in model.state_dict().items() if k not in ('mean','std')}
    digest=hashlib.sha256(b''.join(weights[k].numpy().tobytes() for k in sorted(weights))).hexdigest()
    return model,normal,digest


def train(indices,inner,epochs,data,path,forbidden,seed):
    val,extra,truth,labels=data
    assert set(indices).isdisjoint(forbidden) and (inner is None or set(inner).isdisjoint(indices))
    model,normal,initial=initialization(indices,seed)
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,CONFIG['maximum_epochs'],eta_min=2e-5)
    scaler=torch.amp.GradScaler('cuda');rng=np.random.default_rng(seed);digest=hashlib.sha256()
    history=[];best=-1.;selection=None;state=None;started=time.time()
    for epoch in range(1,epochs+1):
        model.train();total=0.
        for step in range(CONFIG['steps_per_epoch']):
            x,y,signature=full_batch(val,extra,truth,indices,rng);digest.update(signature)
            with torch.autocast('cuda',dtype=torch.float16):objective=loss(model(x),y)
            assert torch.isfinite(objective)
            optimizer.zero_grad(set_to_none=True);scaler.scale(objective).backward();scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(),5.);scaler.step(optimizer);scaler.update();total+=float(objective.detach())
        scheduler.step()
        if epoch%CONFIG['evaluation_interval']==0 or epoch==epochs:
            row=dict(epoch=epoch,training_objective=total/CONFIG['steps_per_epoch'],sampling_sha256=digest.hexdigest())
            if inner is not None:
                chosen,metrics=best_threshold(measured(model,val,truth,inner,THRESHOLDS))
                row.update(inner_candidates=metrics,inner_f1=chosen['f1'])
                if chosen['f1']>best:
                    best=chosen['f1'];selection=dict(epoch=epoch,threshold=chosen['threshold'],f1=best)
                    state=copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()})
            history.append(row)
            print(dict(checkpoint=path.relative_to(OUT).as_posix(),epoch=epoch,loss=row['training_objective'],inner_f1=row.get('inner_f1'),seconds=round(time.time()-started,1)),flush=True)
            if inner is not None and epoch-selection['epoch']>=CONFIG['patience_epochs']:break
    if inner is not None:model.load_state_dict(state)
    saved=dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},channels=4,config=CONFIG,training_seed=seed,
        training_indices=list(map(int,indices)),inner_validation_indices=None if inner is None else list(map(int,inner)),
        normalization_indices=normal,auxiliary_normal_count=800,epochs_trained=epoch,history=history,selection=selection,
        initial_parameters_sha256=initial,sampling_sha256=digest.hexdigest(),source_sha256=sha(__file__),input_protocol_sha256=sha(OUT/'input_protocol.json'))
    path.parent.mkdir(parents=True,exist_ok=True);torch.save(saved,path);return model,saved


def finish(report,path):
    report['out_of_fold']=hw2.confusion_metrics(*np.sum([np.sum(f['held_out_counts'],0) for f in report['folds']],0))
    hw2.write_json(path,report);print(dict(completed=report['variant'],fold_seed=report['fold_seed'],f1=report['out_of_fold']['f1']),flush=True)


def validate(seed,data,training_seed=42):
    p=prepare();val,extra,truth,labels=data;variant=f'full_precision_s{training_seed}'
    directory=OUT/variant;directory.mkdir(parents=True,exist_ok=True);path=directory/f'validation_{seed}.json'
    if path.exists():return
    report=dict(variant=variant,fold_seed=seed,training_seed=training_seed,source_sha256=sha(__file__),config=CONFIG,input_protocol_sha256=sha(OUT/'input_protocol.json'),official_test_loaded=False,folds=[])
    for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(np.arange(350),labels)):
        a,b=train_test_split(fit,test_size=.25,random_state=seed+fold,stratify=labels[fit]);prefix=f'{seed}_fold{fold}'
        model,inner_state=train(a,b,CONFIG['maximum_epochs'],data,directory/f'{prefix}_inner.pt',set(held),training_seed)
        chosen=inner_state['selection'];del model;torch.cuda.empty_cache()
        model,state=train(fit,None,chosen['epoch'],data,directory/f'{prefix}_outer.pt',set(held),training_seed)
        x=measured(model,val,truth,fit,[chosen['threshold']])[chosen['threshold']]
        y=measured(model,val,truth,held,[chosen['threshold']])[chosen['threshold']]
        report['folds'].append(dict(fold=fold,fitting_indices=fit.tolist(),held_out_indices=held.tolist(),
            inner_fitting_indices=a.tolist(),inner_validation_indices=b.tolist(),selection=chosen,inner_history=inner_state['history'],
            selected_epochs=chosen['epoch'],threshold=chosen['threshold'],inference_method='full',
            inner_checkpoint=f'{variant}/{prefix}_inner.pt',outer_checkpoint=f'{variant}/{prefix}_outer.pt',
            fitting_counts=x.tolist(),held_out_counts=y.tolist(),fitting=hw2.confusion_metrics(*x.sum(0)),held_out=hw2.confusion_metrics(*y.sum(0))))
        print(dict(variant=variant,seed=seed,fold=fold,fit_f1=report['folds'][-1]['fitting']['f1'],held_f1=report['folds'][-1]['held_out']['f1']),flush=True)
        del model;torch.cuda.empty_cache()
    finish(report,path)


def robustness_decision():
    records=[]
    for seed in FOLD_SEEDS:
        r=v2.read(OUT/'full_precision_s42'/f'validation_{seed}.json')
        before=v2.read(old.OUT/'original_ae'/f'validation_{seed}.json')['out_of_fold']['f1']
        gap=max(f['fitting']['f1']-f['held_out']['f1'] for f in r['folds'])
        records.append(dict(fold_seed=seed,gain_over_old_unet=r['out_of_fold']['f1']-before,maximum_fold_fit_minus_held=gap))
    repeat=all(r['gain_over_old_unet']>.02 and r['maximum_fold_fit_minus_held']<.10 for r in records)
    result=dict(repeat_training_seed123=repeat,predeclared_gate=ROBUSTNESS_GATE,records=records,
                source_sha256=sha(__file__),official_test_loaded=False)
    hw2.write_json(OUT/'robustness_gate.json',result);return repeat


def run():
    prepare();data=old.load()
    # Run the newly requested training while leaving the old weights untouched.
    for seed in FOLD_SEEDS:validate(seed,data)
    if robustness_decision():
        for seed in FOLD_SEEDS:validate(seed,data,123)
    for variant in INFERENCE_VARIANTS:
        for seed in FOLD_SEEDS:recalibrate(variant,seed,data)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','run']);args=parser.parse_args()
    install_test_guard();torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.command=='prepare':prepare()
        else:run()

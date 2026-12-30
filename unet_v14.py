"""Small dense U-Net: original-only versus original plus three frozen AE residuals.

All training and model/threshold selection use official Train only. The 350-image
validation pool is reused; outer folds are grouped by original image, not patches.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
from pathlib import Path
import sys
import time
import numpy as np
from scipy.ndimage import binary_closing, label
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F
import hw2
import optimize_hw2 as v2
import round3_hw2 as v3
import round4_hw2 as v4
import tta_v13 as prior

OUT = hw2.RESULTS / 'optimization_v14'
CACHE = hw2.ROOT / '.cache/unet_v14'
VARIANTS = ('original_ae', 'original_only')
FOLD_SEEDS = (20261006, 20261016)
CONFIG = dict(width=8, dropout=.10, patch_size=256, batch_size=8,
              steps_per_epoch=16, maximum_epochs=40, evaluation_interval=5,
              patience_epochs=10, learning_rate=.001, weight_decay=.001,
              positive_weight=20., dice_weight=.5, training_seed=42,
              thresholds=[.20, .35, .50, .65, .80], minimum_area=12,
              closing=3, border=8, augmentation='horizontal and vertical flips',
              precision='AMP float16 training; FP32 evaluation')
DEPENDENCIES = ['hw2.py','optimize_hw2.py','round3_hw2.py','round4_hw2.py',
                'tta_v13.py','multiscale_hw2.py','scripts/check_round7.py']
ADOPTION = dict(minimum_f1_improvement_each_split=.003,
                paired_95_lower_bound_above_zero=True,
                maximum_fold_fit_minus_held=.10,
                require_both_split_seeds=True, no_test_selection=True)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()


def install_test_guard():
    forbidden=(hw2.ROOT/'data/Class8/Test').resolve()
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,Path)):
            p=Path(args[0]).resolve()
            if p==forbidden or forbidden in p.parents:
                raise RuntimeError('Round 14 forbids official Test image access.')
    sys.addaudithook(audit)


class Block(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU(),
                               nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(4,b),nn.SiLU())
    def forward(self,x): return self.net(x)


class SmallUNet(nn.Module):
    def __init__(self,channels,width=8,dropout=.10):
        super().__init__()
        self.channels=channels
        self.register_buffer('mean',torch.zeros(1,channels,1,1))
        self.register_buffer('std',torch.ones(1,channels,1,1))
        self.down=nn.ModuleList([Block(channels,width),Block(width,2*width),
                                 Block(2*width,4*width),Block(4*width,8*width)])
        self.dropout=nn.Dropout2d(dropout)
        self.up=nn.ModuleList([Block(12*width,4*width),Block(6*width,2*width),Block(3*width,width)])
        self.output=nn.Conv2d(width,1,1)
        nn.init.constant_(self.output.bias,-4.)

    def forward(self,x):
        x=(x[:,:self.channels].float()-self.mean)/self.std
        skips=[]
        for block in self.down[:-1]:
            x=block(x);skips.append(x);x=F.max_pool2d(x,2)
        x=self.dropout(self.down[-1](x))
        for block,skip in zip(self.up,reversed(skips)):
            x=F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False)
            x=block(torch.cat([x,skip],1))
        return self.output(x)


def prepare():
    path=OUT/'input_protocol.json'
    if path.exists():
        p=v2.read(path);assert p['source_sha256']==sha(__file__) and p['config']==CONFIG;return p
    verified=v2.read(prior.OUT/'verification.json')
    assert verified['passed'] and not verified['adopt_candidate']
    frozen=v2.read(v4.OUT/'frozen_selection.json')
    for p,d in frozen['source_sha256'].items():assert sha(hw2.ROOT/p)==d
    for p,d in frozen['checkpoint_sha256'].items():assert sha(hw2.RESULTS/p)==d
    splits=v2.read(hw2.RESULTS/'splits.json')
    validation=splits['validation_normal']+splits['validation_defective']
    extra=splits['train_normal']
    assert len(extra)==800 and len(validation)==350
    assert {r['image'] for r in extra}.isdisjoint(r['image'] for r in validation)
    assert all(not r['defective'] and r['mask'] is None for r in extra)
    channels={v:(1 if v=='original_only' else 4) for v in VARIANTS}
    result=dict(source_sha256=sha(__file__),dependency_sha256={p:sha(hw2.ROOT/p) for p in DEPENDENCIES},
        prior_verification_sha256=sha(prior.OUT/'verification.json'),checkpoint_sha256=frozen['checkpoint_sha256'],
        variants=list(VARIANTS),channels=channels,config=CONFIG,adoption=ADOPTION,fold_seeds=list(FOLD_SEEDS),
        parameter_counts={v:sum(p.numel() for p in SmallUNet(c).parameters()) for v,c in channels.items()},
        validation_images=[r['image'] for r in validation],extra_normal_images=[r['image'] for r in extra],
        source_cache_sha256={n:sha(v2.CACHE/n) for n in ['images.npy','truth.npy','signed.npy','denoise_seed42.npy','denoise_seed123.npy']},
        baseline_sha256={str(s):sha(prior.OUT/'baseline'/f'validation_{s}.json') for s in FOLD_SEEDS},
        official_test_loaded=False,neural_ae_weights_fixed=True,
        description='Two input ablations, one fixed 8/16/32/64-channel U-Net. Three signed reconstruction-minus-original residuals; no teacher parameters or weak labels in inference. Fit-only normal-image channel normalization. Each outer training fold splits 25% for inner selection; only inner F1 chooses epoch and threshold, then retrain from identical initialization on the entire outer fitting fold for that epoch count. All 800 AE-training normal images are auxiliary negatives, never in held folds. Balanced normal/defect 256 crops; 75% of defect crops are centered near fitting weak masks, 25% random. Horizontal/vertical flips apply to inputs and masks together; no rotations. Weighted BCE plus soft Dice. FP16 input cache, AMP training, FP32 full-512 inference. Threshold, closing3, border8 and minimum area12 are frozen before scoring. Same original-image outer folds and frozen geometry-policy baseline as round 13. This pool has been reused; no claim of fresh holdout.')
    hw2.write_json(path,result);return result


@torch.inference_mode()
def cache():
    p=prepare();path=OUT/'input_cache.json'
    if path.exists():
        saved=v2.read(path)
        for n,d in saved['sha256'].items():assert sha(CACHE/n)==d
        return
    CACHE.mkdir(parents=True,exist_ok=True)
    val=np.lib.format.open_memmap(CACHE/'validation.npy',mode='w+',dtype=np.float16,shape=(350,4,512,512))
    images=np.load(v2.CACHE/'images.npy',mmap_mode='r')
    residuals=[np.load(v2.CACHE/n,mmap_mode='r') for n in ['signed.npy','denoise_seed42.npy','denoise_seed123.npy']]
    for i in range(350):val[i]=np.stack([images[i],*(a[i] for a in residuals)])
    val.flush();del val
    extra=np.lib.format.open_memmap(CACHE/'extra_normal.npy',mode='w+',dtype=np.float16,shape=(800,4,512,512))
    models=v3.load_models('ensemble',torch.device('cuda'))
    records=v2.read(hw2.RESULTS/'splits.json')['train_normal']
    for start in range(0,800,4):
        x,_=hw2.load_arrays(records[start:start+4],512)
        tensor=torch.from_numpy(x).cuda()
        maps=[(m(tensor)-tensor).squeeze(1).cpu().numpy() for m in models.values()]
        extra[start:start+len(x)]=np.stack([x[:,0],*maps],axis=1)
        if start%100==0:print('AE inputs cached',min(start+4,800),flush=True)
    extra.flush();del extra,models;torch.cuda.empty_cache()
    sums=[]
    for n in ['validation.npy','extra_normal.npy']:
        a=np.load(CACHE/n,mmap_mode='r');s=np.empty((len(a),4,2),np.float64)
        for i in range(len(a)):
            x=np.asarray(a[i],np.float64);s[i,:,0]=x.sum((1,2));s[i,:,1]=(x*x).sum((1,2))
        np.save(CACHE/(Path(n).stem+'_moments.npy'),s);sums.append(n)
    files=['validation.npy','extra_normal.npy','validation_moments.npy','extra_normal_moments.npy']
    hw2.write_json(path,dict(source_sha256=p['source_sha256'],input_protocol_sha256=sha(OUT/'input_protocol.json'),
        sha256={n:sha(CACHE/n) for n in files},shape_validation=[350,4,512,512],shape_extra_normal=[800,4,512,512],
        dtype='float16',official_test_loaded=False))


def load():
    val=np.load(CACHE/'validation.npy',mmap_mode='r')
    extra=np.load(CACHE/'extra_normal.npy',mmap_mode='r')
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r')
    labels=np.r_[np.zeros(200,np.int64),np.ones(150,np.int64)]
    return val,extra,truth,labels


def normalization(indices,channels):
    a=np.load(CACHE/'validation_moments.npy',mmap_mode='r')
    b=np.load(CACHE/'extra_normal_moments.npy',mmap_mode='r')
    normal=np.asarray([i for i in indices if i<200],int)
    total=a[normal,:channels].sum(0)+b[:,:channels].sum(0)
    count=(len(normal)+800)*512*512;mean=total[:,0]/count
    std=np.sqrt(np.maximum(total[:,1]/count-mean*mean,1e-8))
    return mean.tolist(),std.tolist(),normal.tolist()


def new_model(channels,indices):
    hw2.seed_everything(CONFIG['training_seed'])
    model=SmallUNet(channels,CONFIG['width'],CONFIG['dropout']).cuda()
    mean,std,normal=normalization(indices,channels)
    model.mean.copy_(torch.tensor(mean,device='cuda').reshape(1,channels,1,1))
    model.std.copy_(torch.tensor(std,device='cuda').reshape(1,channels,1,1))
    return model,normal


def postprocess(probability,threshold):
    pred=probability>=threshold
    b=CONFIG['border'];pred[:b]=False;pred[-b:]=False;pred[:,:b]=False;pred[:,-b:]=False
    pred=binary_closing(pred,structure=np.ones((CONFIG['closing'],CONFIG['closing']),bool))
    components,n=label(pred)
    sizes=np.bincount(components.ravel());keep=sizes>=CONFIG['minimum_area'];keep[0]=False
    return keep[components]


@torch.inference_mode()
def infer(model,inputs,indices,thresholds):
    model.eval();result={t:[] for t in thresholds}
    for start in range(0,len(indices),4):
        ix=indices[start:start+4]
        x=torch.from_numpy(np.array(inputs[ix,:model.channels],dtype=np.float32)).cuda()
        probability=model(x).sigmoid()[:,0].cpu().numpy()
        for t in thresholds:result[t].extend(postprocess(p,t) for p in probability)
    return {t:np.stack(m) for t,m in result.items()}


def measured(model,inputs,truth,indices,thresholds):
    predictions=infer(model,inputs,indices,thresholds)
    return {t:np.asarray([v2.direct_metrics(p,truth[i]) for p,i in zip(m,indices)]) for t,m in predictions.items()}


def patches(val,extra,truth,indices,channels,rng,centers):
    positive=[i for i in indices if i>=200];negative=[i for i in indices if i<200]
    n=CONFIG['batch_size'];size=CONFIG['patch_size'];xs=[];ys=[];signature=[]
    for j in range(n):
        if j%2==0:
            i=int(rng.choice(positive));source=val;target=truth[i];kind='validation'
        else:
            k=int(rng.integers(len(negative)+len(extra)))
            i=negative[k] if k<len(negative) else k-len(negative)
            source=val if k<len(negative) else extra;target=truth[i] if source is val else None
            kind='validation' if source is val else 'extra'
        if j%2==0 and rng.random()<.75:
            cy,cx=centers[i];y=int(np.clip(cy-size//2+rng.integers(-64,65),0,512-size));x=int(np.clip(cx-size//2+rng.integers(-64,65),0,512-size))
        else:y,x=rng.integers(0,513-size,size=2).tolist()
        a=np.array(source[i,:channels,y:y+size,x:x+size],np.float32)
        b=np.zeros((size,size),np.float32) if target is None else np.array(target[y:y+size,x:x+size],np.float32)
        fy,fx=bool(rng.integers(2)),bool(rng.integers(2))
        if fy:a=a[:,::-1];b=b[::-1]
        if fx:a=a[:,:,::-1];b=b[:,::-1]
        xs.append(np.ascontiguousarray(a));ys.append(np.ascontiguousarray(b));signature.append((kind,i,y,x,fy,fx))
    return torch.from_numpy(np.stack(xs)).cuda(),torch.from_numpy(np.stack(ys)[:,None]).cuda(),repr(signature).encode()


def loss(logits,target):
    z=logits.float()
    bce=F.binary_cross_entropy_with_logits(z,target,pos_weight=torch.tensor(CONFIG['positive_weight'],device=z.device))
    p=z.sigmoid();dice=1-(2*(p*target).sum((1,2,3))+1)/(p.sum((1,2,3))+target.sum((1,2,3))+1)
    return (1-CONFIG['dice_weight'])*bce+CONFIG['dice_weight']*dice.mean()


def train(channels,indices,inner,epochs,data,path,forbidden):
    val,extra,truth,labels=data
    assert set(indices).isdisjoint(forbidden) and (inner is None or set(inner).isdisjoint(indices))
    model,normal=new_model(channels,indices);initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k not in ('mean','std')}
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,CONFIG['maximum_epochs'],eta_min=5e-5)
    scaler=torch.amp.GradScaler('cuda');rng=np.random.default_rng(CONFIG['training_seed']);digest=hashlib.sha256()
    centers={i:np.argwhere(truth[i]).mean(0) for i in indices if i>=200}
    best=-1.;selected=None;history=[];state=None;started=time.time()
    for epoch in range(1,epochs+1):
        model.train();total=0.
        for step in range(CONFIG['steps_per_epoch']):
            x,y,signature=patches(val,extra,truth,indices,channels,rng,centers);digest.update(signature)
            with torch.autocast('cuda',dtype=torch.float16):objective=loss(model(x),y)
            assert torch.isfinite(objective)
            optimizer.zero_grad(set_to_none=True);scaler.scale(objective).backward();scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(),5.);scaler.step(optimizer);scaler.update();total+=float(objective.detach())
        scheduler.step()
        if epoch%CONFIG['evaluation_interval']==0 or epoch==epochs:
            row=dict(epoch=epoch,training_objective=total/CONFIG['steps_per_epoch'],sampling_sha256=digest.hexdigest())
            if inner is not None:
                counts=measured(model,val,truth,inner,CONFIG['thresholds'])
                metrics=[dict(threshold=t,**hw2.confusion_metrics(*c.sum(0))) for t,c in counts.items()]
                chosen=max(metrics,key=lambda m:m['f1']);row.update(inner_candidates=metrics,inner_f1=chosen['f1'])
                if chosen['f1']>best:
                    best=chosen['f1'];selected=dict(epoch=epoch,threshold=chosen['threshold'],f1=best)
                    state=copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()})
            history.append(row)
            print(dict(checkpoint=path.relative_to(OUT).as_posix(),**{k:v for k,v in row.items() if k!='inner_candidates'},seconds=round(time.time()-started,1)),flush=True)
            if inner is not None and epoch-selected['epoch']>=CONFIG['patience_epochs']:break
    if inner is not None:model.load_state_dict(state)
    checkpoint=dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},channels=channels,
        config=CONFIG,normalization_indices=normal,auxiliary_normal_count=800,training_indices=list(map(int,indices)),
        inner_validation_indices=None if inner is None else list(map(int,inner)),history=history,selection=selected,
        epochs_trained=epoch,sampling_sha256=digest.hexdigest(),source_sha256=sha(__file__),
        initial_parameters_sha256=hashlib.sha256(b''.join(initial[k].numpy().tobytes() for k in sorted(initial))).hexdigest(),
        input_protocol_sha256=sha(OUT/'input_protocol.json'))
    path.parent.mkdir(parents=True,exist_ok=True);torch.save(checkpoint,path)
    return model,checkpoint


def validate(variant,seed,data):
    p=prepare();val,extra,truth,labels=data;directory=OUT/variant;directory.mkdir(parents=True,exist_ok=True)
    path=directory/f'validation_{seed}.json'
    if path.exists():print('Retaining completed',variant,seed,flush=True);return
    report=dict(variant=variant,fold_seed=seed,config=CONFIG,source_sha256=sha(__file__),input_protocol_sha256=sha(OUT/'input_protocol.json'),official_test_loaded=False,folds=[])
    for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(np.arange(350),labels)):
        train_ix,inner_ix=train_test_split(fit,test_size=.25,random_state=seed+fold,stratify=labels[fit])
        channels=p['channels'][variant];prefix=f'{seed}_fold{fold}'
        inner_model,inner_state=train(channels,train_ix,inner_ix,CONFIG['maximum_epochs'],data,directory/f'{prefix}_inner.pt',set(held))
        chosen=inner_state['selection'];del inner_model;torch.cuda.empty_cache()
        model,state=train(channels,fit,None,chosen['epoch'],data,directory/f'{prefix}_outer.pt',set(held))
        a=measured(model,val,truth,fit,[chosen['threshold']])[chosen['threshold']]
        b=measured(model,val,truth,held,[chosen['threshold']])[chosen['threshold']]
        report['folds'].append(dict(fold=fold,fitting_indices=fit.tolist(),held_out_indices=held.tolist(),
            inner_fitting_indices=train_ix.tolist(),inner_validation_indices=inner_ix.tolist(),selection=chosen,
            inner_history=inner_state['history'],selected_epochs=chosen['epoch'],threshold=chosen['threshold'],
            fitting_counts=a.tolist(),held_out_counts=b.tolist(),fitting=hw2.confusion_metrics(*a.sum(0)),held_out=hw2.confusion_metrics(*b.sum(0)),
            inner_checkpoint=f'{variant}/{prefix}_inner.pt',outer_checkpoint=f'{variant}/{prefix}_outer.pt',
            inner_sampling_sha256=inner_state['sampling_sha256'],outer_sampling_sha256=state['sampling_sha256']))
        print(dict(variant=variant,seed=seed,fold=fold,fitting_f1=report['folds'][-1]['fitting']['f1'],held_f1=report['folds'][-1]['held_out']['f1']),flush=True)
        del model;torch.cuda.empty_cache()
    report['out_of_fold']=hw2.confusion_metrics(*np.sum([np.sum(f['held_out_counts'],0) for f in report['folds']],0))
    hw2.write_json(path,report);print(dict(completed=variant,seed=seed,f1=report['out_of_fold']['f1']),flush=True)


def run():
    prepare();cache();data=load()
    for variant in VARIANTS:
        for seed in FOLD_SEEDS:validate(variant,seed,data)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','run']);args=parser.parse_args()
    install_test_guard();torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        if args.command=='prepare':prepare()
        else:run()

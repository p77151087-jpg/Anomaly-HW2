"""Locked 2x2 simulator/target ablation of full joint DRAEM.

All four arms train on the same 800 normal images, initialization, sample keys,
DTD appearances, clean coin, beta and update budget. Weak proxy targets are
constructed from synthetic support alone; no real labels enter gradients.
"""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import draem_v17 as base
import numpy as np
import torch
import cv2
from scipy.ndimage import label
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from sklearn.model_selection import StratifiedKFold,train_test_split
import hw2,optimize_hw2 as v2

ROOT=base.ROOT
OUT=ROOT/'results/optimization_v18'
ARMS=['perlin_exact','perlin_ellipse','crack_exact','crack_ellipse']
CONFIG=dict(base.CONFIG,synthetic='Matched stateless DTD/Perlin versus thin curved support; exact versus enclosing ellipse proxy',
    proxy='Each synthetic connected component: unweighted PCA enclosing ellipse, axes +2 pixels; no real labels',
    sample_seed_formula='(training_seed*1000003 + draw_index + 18*10007) mod 2**31',
    crack='Single rotated quadratic-curved line, length 24–144, full width 1–5 at 256; fixed synthetic ranges',
    primary='Inner-only selection of arm, checkpoint, raw/ellipse rule and threshold')
SOURCES=['draem_v18.py','scripts/check_round18.py','scripts/run_round18.py','qa/preflight_draem18.py']
EPOCHS=list(range(10,101,10))

def proxy_ellipse(support):
    """Enclose every synthetic connected component, with fixed padding."""
    support=np.asarray(support,bool);out=np.zeros_like(support)
    labels,n=label(support)
    for k in range(1,n+1):
        yy,xx=np.nonzero(labels==k);x=xx.astype(float);y=yy.astype(float)
        cx,cy=x.mean(),y.mean();d=np.stack([x-cx,y-cy]);vals,vec=np.linalg.eigh(d@d.T/len(x))
        axes=np.maximum(2*np.sqrt(np.maximum(vals[::-1],0)),.75);u,v=vec[:,-1]
        radius=np.sqrt(np.max(((d[0]*u+d[1]*v)/axes[0])**2+((-d[0]*v+d[1]*u)/axes[1])**2))
        a,b=axes*max(1.,radius)+2.
        extent=np.ceil(max(a,b)+1);x0=max(0,int(np.floor(cx-extent)));x1=min(256,int(np.ceil(cx+extent))+1)
        y0=max(0,int(np.floor(cy-extent)));y1=min(256,int(np.ceil(cy+extent))+1)
        Y,X=np.ogrid[y0:y1,x0:x1];dx=X-cx;dy=Y-cy
        out[y0:y1,x0:x1]|=((dx*u+dy*v)/a)**2+((-dx*v+dy*u)/b)**2<=1
    assert np.all(out[support])
    return out.astype(np.float32)

def crack_support(key):
    rng=np.random.RandomState((key+450001)%2**32)
    length=rng.uniform(24,144);width=int(rng.randint(1,6));theta=rng.uniform(-np.pi,np.pi)
    center=rng.uniform(80,176,size=2);bend=rng.uniform(-.14,.14)*length
    t=np.linspace(-.5,.5,160);u=t*length;v=4*bend*(t*t-.25)
    x=center[0]+u*np.cos(theta)-v*np.sin(theta);y=center[1]+u*np.sin(theta)+v*np.cos(theta)
    points=np.rint(np.stack([x,y],1)).astype(np.int32)
    out=np.zeros((256,256),np.uint8);cv2.polylines(out,[points],False,1,width,lineType=cv2.LINE_8)
    return out.astype(np.float32)

def texture_augmenter(key):
    # Fresh author-configured augmenters avoid serialized process-local state.
    iaa=base.ia.augmenters
    augmenters=[iaa.GammaContrast((.5,2.),per_channel=True,seed=key+20),
        iaa.MultiplyAndAddToBrightness(mul=(.8,1.2),add=(-30,30),seed=key+21),
        iaa.pillike.EnhanceSharpness(seed=key+22),
        iaa.AddToHueAndSaturation((-50,50),per_channel=True,seed=key+23),
        iaa.Solarize(.5,threshold=(32,128),seed=key+24),iaa.Posterize(seed=key+25),
        iaa.Invert(seed=key+26),iaa.pillike.Autocontrast(seed=key+27),
        iaa.pillike.Equalize(seed=key+28),iaa.Affine(rotate=(-45,45),seed=key+29)]
    selected=np.random.choice(10,3,replace=False)
    aug=iaa.Sequential([augmenters[j] for j in selected],seed=key+200)
    aug.seed_(key+200,deterministic_too=True)
    return aug

class MatchedDataset(Dataset):
    def __init__(self,records,arm,seed,length=25600,offset=0):
        assert arm in ARMS and all(not r['defective'] and r['mask'] is None for r in records)
        self.inner=base.NormalDataset(records);self.arm=arm;self.seed=seed;self.length=length;self.offset=offset
    def __len__(self):return self.length
    def __getitem__(self,index):
        key=(self.seed*1000003+index+self.offset+18*10007)%2**31
        torch.manual_seed(key);np.random.seed(key);base.ia.seed(key)
        self.inner.rot.seed_(key+1)
        for j,aug in enumerate(self.inner.augmenters):aug.seed_(key+20+j)
        idx=torch.randint(0,len(self.inner.image_paths),(1,)).item()
        dtd=torch.randint(0,len(self.inner.anomaly_source_paths),(1,)).item()
        image=cv2.resize(cv2.imread(self.inner.image_paths[idx]),(256,256))
        if torch.rand(1).item()>.7:image=self.inner.rot(image=image)
        clean=image.astype(np.float32)/255.
        aug=texture_augmenter(key)
        texture=aug(image=cv2.resize(cv2.imread(self.inner.anomaly_source_paths[dtd]),(256,256))).astype(np.float32)/255.
        sx=2**torch.randint(0,6,(1,)).item();sy=2**torch.randint(0,6,(1,)).item()
        from perlin import rand_perlin_2d_np
        perlin=self.inner.rot(image=rand_perlin_2d_np((256,256),(sx,sy)))>.5
        beta=torch.rand(1).item()*.8;attempt=torch.rand(1).item()<=.5
        support=perlin.astype(np.float32) if self.arm.startswith('perlin') else crack_support(key)
        if not attempt:support[:]=0
        damaged=(1-beta)*texture+beta*clean
        corrupted=clean*(1-support[:,:,None])+damaged*support[:,:,None]
        target=proxy_ellipse(support) if self.arm.endswith('ellipse') else support
        common=hashlib.sha256(clean.tobytes()+texture.tobytes()+np.array([idx,dtd,beta,attempt],np.float64).tobytes()).digest()
        return dict(image=clean.transpose(2,0,1),augmented_image=corrupted.transpose(2,0,1),
            anomaly_mask=target[None],support=support[None],idx=idx,dtd=dtd,key=key,
            common_signature=np.frombuffer(common,dtype=np.uint8).copy())

def prepare():
    path=OUT/'input_protocol.json';p17=base.prepare()
    if path.exists():
        p=v2.read(path);assert p['config']==CONFIG and p['arms']==ARMS
        for n,d in p['source_sha256'].items():assert base.sha(ROOT/n)==d,n
        for n,d in p['dependency_sha256'].items():assert base.sha(ROOT/n)==d,n
        return p
    p=dict(config=CONFIG,arms=ARMS,adoption=base.ADOPTION,source_sha256={n:base.sha(ROOT/n) for n in SOURCES},
        dependency_sha256={**p17['dependency_sha256'],'draem_v17.py':base.sha(ROOT/'draem_v17.py'),
            'scripts/check_round17.py':base.sha(ROOT/'scripts/check_round17.py')},
        official_source_manifest=p17['official_source_manifest'],dtd_manifest_sha256=p17['dtd_manifest_sha256'],
        source_cache_sha256=p17['source_cache_sha256'],training_images=p17['training_images'],validation_images=p17['validation_images'],
        original_ae_sha256=p17['original_ae_sha256'],prior_unet_sha256=p17['prior_unet_sha256'],
        baseline_sha256=p17['reference_sha256'],parent_protocol_sha256=base.sha(base.OUT/'input_protocol.json'),
        real_defect_gradient_training=False,proxy_uses_real_masks=False,official_test_loaded=False,official_test_evaluation_rounds=4,
        budget=dict(epochs=100,steps_per_arm=3200,draws_per_arm=25600,checkpoint_epochs=EPOCHS),
        primary_selection='Each inner70 chooses arm + epoch + raw/ellipse + threshold jointly. Outer70 never selects an arm.',
        replication='Train all four arms with seed123 only if seed42 primary clears all fixed baseline gain/CI/gap/normalFP gates.',
        limitations='Exploratory follow-up motivated by prior validation results; same validation pool reused. Synthetic ellipse proxy is heuristic and unvalidated as a true DAGM annotator. Perlin can contain multiple regions; each gets a separate ellipse. Stateless paired draws differ from round17 worker-state draws, so fresh perlin_exact is the causal control. 100x32 budget is not full 700-epoch author reproduction.')
    OUT.mkdir(parents=True,exist_ok=True);hw2.write_json(path,p);return p

def directory(arm,seed):return OUT/arm/f'seed{seed}'

@torch.inference_mode()
def normal_mse(r,records):
    r.eval();values=[]
    for start in range(0,len(records),8):
        x=np.stack([cv2.resize(cv2.imread(str(ROOT/v['image'])),(256,256)).astype(np.float32).transpose(2,0,1)/255. for v in records[start:start+8]])
        t=torch.from_numpy(x).cuda();values.extend((r(t)-t).square().mean((1,2,3)).cpu().numpy())
    return np.asarray(values,np.float64)

@torch.inference_mode()
def synthetic_diagnosis(r,s,seed,arm,splits):
    r.eval();s.eval();rows=[]
    for name,records in [('train_normal',splits['train_normal']),('held_normal',splits['validation_normal'])]:
        dataset=MatchedDataset(records,arm,seed,length=64,offset=1000000);counts=np.zeros(4,np.int64);mse=[];digest=hashlib.sha256()
        for start in range(0,64,8):
            batch=[dataset[i] for i in range(start,start+8)]
            a=torch.from_numpy(np.stack([x['augmented_image'] for x in batch])).cuda()
            clean=torch.from_numpy(np.stack([x['image'] for x in batch])).cuda()
            rec=r(a);p=s(torch.cat([rec,a],1)).softmax(1)[:,1].cpu().numpy()
            for prob,item in zip(p,batch):
                mask=item['anomaly_mask'][0].astype(bool);counts+=v2.direct_metrics(prob>=.5,mask);digest.update(mask.tobytes())
            mse.extend((rec-clean).square().mean((1,2,3)).cpu().numpy())
        rows.append(dict(group=name,metrics=hw2.confusion_metrics(*counts),reconstruction_mse=float(np.mean(mse)),mask_sha256=digest.hexdigest(),samples=64))
    assert rows[0]['mask_sha256']==rows[1]['mask_sha256']
    return dict(epoch=100,threshold=.5,groups=rows,fit_minus_held_f1=rows[0]['metrics']['f1']-rows[1]['metrics']['f1'],
        no_model_selection=True,not_real_homework_f1=True,limitations='Same DTD sources and simulator as training; only held normal textures, not new anomaly categories.')

def training(arm,seed):
    protocol=prepare();dest=directory(arm,seed);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'history.json').exists():return
    assert not (dest/'progress.json').exists(),'Interrupted run requires explicit reviewed restart; no silent overwrite.'
    splits=v2.read(hw2.RESULTS/'splits.json');train=splits['train_normal'];val=splits['validation_normal']+splits['validation_defective']
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r');r,s=base.models(seed);initial=base.parameter_digest(r,s)
    optimizer=torch.optim.Adam([*r.parameters(),*s.parameters()],lr=.0001)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,[80,90],gamma=.2)
    loader=DataLoader(MatchedDataset(train,arm,seed),batch_size=8,num_workers=4,persistent_workers=True,
        worker_init_fn=base.worker_seed,generator=torch.Generator().manual_seed(seed+987),pin_memory=True)
    ssim=base.SSIM();focal=base.FocalLoss();history=[];common=hashlib.sha256();inputs=hashlib.sha256();targets=hashlib.sha256()
    totals=np.zeros(3);start=time.time()
    for step,batch in enumerate(loader,1):
        assert batch['idx'].min()>=0 and batch['idx'].max()<800
        common.update(batch['common_signature'].numpy().tobytes())
        inputs.update(batch['augmented_image'].numpy().tobytes());targets.update(batch['anomaly_mask'].numpy().tobytes())
        clean=batch['image'].cuda(non_blocking=True);aug=batch['augmented_image'].cuda(non_blocking=True);mask=batch['anomaly_mask'].cuda(non_blocking=True)
        r.train();s.train();optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            rec=r(aug);logits=s(torch.cat([rec,aug],1))
        losses=[F.mse_loss(rec.float(),clean),ssim(rec.float(),clean),focal(logits.float().softmax(1),mask)]
        loss=sum(losses);assert torch.isfinite(loss);loss.backward();optimizer.step()
        totals+=np.array([float(x.detach()) for x in losses])
        if step%32:continue
        epoch=step//32;scheduler.step();row=dict(epoch=epoch,losses=(totals/32).tolist(),
            common_sampling_sha256=common.hexdigest(),input_sha256=inputs.hexdigest(),target_sha256=targets.hexdigest())
        if epoch%10==0:
            prob,mse=base.probabilities(r,s,val);table=base.counts_table(prob,truth)
            saved=base.state(r,s);saved.update(epoch=epoch,seed=seed,arm=arm,initial_parameters_sha256=initial,config=CONFIG,
                source_sha256=base.sha(__file__),input_protocol_sha256=base.sha(OUT/'input_protocol.json'),training_images=protocol['training_images'],
                common_sampling_sha256=common.hexdigest(),input_sha256=inputs.hexdigest(),target_sha256=targets.hexdigest())
            checkpoint=dest/f'epoch{epoch}.pt';torch.save(saved,checkpoint);del saved
            np.save(dest/f'epoch{epoch}_prob.npy',prob)
            hw2.write_json(dest/f'epoch{epoch}_table.json',dict(epoch=epoch,seed=seed,arm=arm,candidates=table,
                probability_sha256=hashlib.sha256(prob.tobytes()).hexdigest(),normal_validation_mse=mse[:200].tolist(),
                checkpoint_sha256=base.sha(checkpoint),source_sha256=base.sha(__file__)))
            row['normal_validation_mse']=float(mse[:200].mean());del prob
        history.append(row);totals[:]=0
        hw2.write_json(dest/'progress.json',dict(arm=arm,seed=seed,epochs_finished=epoch,gradient_steps=step,history=history))
        if epoch%5==0:print(dict(arm=arm,seed=seed,epoch=epoch,losses=row['losses'],seconds=round(time.time()-start,1)),flush=True)
    assert step==3200
    train_mse=normal_mse(r,train);held_mse=normal_mse(r,splits['validation_normal'])
    hw2.write_json(dest/'normal_reconstruction.json',dict(epoch=100,train_mse=train_mse.tolist(),held_mse=held_mse.tolist(),
        train_mean=float(train_mse.mean()),held_mean=float(held_mse.mean()),relative_gap=float(held_mse.mean()/train_mse.mean()-1)))
    hw2.write_json(dest/'synthetic_diagnosis.json',synthetic_diagnosis(r,s,seed,arm,splits))
    final=base.parameter_digest(r,s);assert final!=initial
    hw2.write_json(dest/'history.json',dict(arm=arm,seed=seed,epochs=100,gradient_steps=3200,initial_parameters_sha256=initial,
        final_parameters_sha256=final,history=history,source_sha256=base.sha(__file__),official_test_loaded=False))
    del r,s,optimizer,loader;torch.cuda.empty_cache()

def tables_for(seed):
    return [v2.read(directory(arm,seed)/f'epoch{e}_table.json') for arm in ARMS for e in EPOCHS]

def validate(seed):
    tables=tables_for(seed);labels=np.r_[np.zeros(200,int),np.ones(150,int)]
    for fs in base.FOLD_SEEDS:
        pooled={n:np.zeros((350,4),np.int64) for n in ARMS+['inner_selected']};folds=[]
        for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=fs).split(np.arange(350),labels)):
            a,b=train_test_split(fit,test_size=.25,random_state=fs+fold,stratify=labels[fit]);selections={}
            for name in ARMS+['inner_selected']:
                choices=[]
                for t in tables:
                    if name!='inner_selected' and t['arm']!=name:continue
                    for row in t['candidates']:
                        c=np.asarray(row['counts'],np.int64)
                        choices.append(dict(arm=t['arm'],epoch=t['epoch'],candidate=row['candidate'],f1=hw2.confusion_metrics(*c[b].sum(0))['f1']))
                best=max(choices,key=lambda x:x['f1']);t=next(t for t in tables if t['arm']==best['arm'] and t['epoch']==best['epoch'])
                c=np.array(next(r for r in t['candidates'] if r['candidate']==best['candidate'])['counts'])
                selections[name]=dict(**best,inner_candidate_scores=choices,inner_counts=c[b].tolist(),fitting_counts=c[fit].tolist(),held_out_counts=c[held].tolist(),
                    fitting=hw2.confusion_metrics(*c[fit].sum(0)),held_out=hw2.confusion_metrics(*c[held].sum(0)),checkpoint_sha256=t['checkpoint_sha256'])
                pooled[name][held]=c[held]
            folds.append(dict(fold=fold,fitting_indices=fit.tolist(),held_out_indices=held.tolist(),inner_fitting_indices=a.tolist(),inner_validation_indices=b.tolist(),selections=selections))
        report=dict(training_seed=seed,fold_seed=fs,folds=folds,out_of_fold={n:hw2.confusion_metrics(*c.sum(0)) for n,c in pooled.items()},
            source_sha256=base.sha(__file__),input_protocol_sha256=base.sha(OUT/'input_protocol.json'),official_test_loaded=False)
        hw2.write_json(OUT/f'validation_seed{seed}_{fs}.json',report)
        print(dict(seed=seed,fold_seed=fs,f1={n:m['f1'] for n,m in report['out_of_fold'].items()}),flush=True)

def summarize(seed):
    from scripts.check_round7 import paired
    rows=[]
    for fs in base.FOLD_SEEDS:
        report=v2.read(OUT/f'validation_seed{seed}_{fs}.json');prior=v2.read(base.old.prior.OUT/'baseline'/f'validation_{fs}.json')
        baseline=np.zeros((350,4),np.int64)
        for f in prior['folds']:baseline[f['held_out_indices']]=f['held_out_counts']
        for name in ARMS+['inner_selected']:
            c=np.zeros_like(baseline)
            for f in report['folds']:c[f['held_out_indices']]=f['selections'][name]['held_out_counts']
            metrics=hw2.confusion_metrics(*c.sum(0));bm=hw2.confusion_metrics(*baseline.sum(0))
            rows.append(dict(arm=name,training_seed=seed,fold_seed=fs,held_out=metrics,baseline_f1=bm['f1'],difference=metrics['f1']-bm['f1'],
                paired_baseline_difference_95=paired(baseline,c),maximum_calibration_minus_held=max(f['selections'][name]['fitting']['f1']-f['selections'][name]['held_out']['f1'] for f in report['folds']),
                normal_false_images=int((c[:200,1]>0).sum()),baseline_normal_false_images=int((baseline[:200,1]>0).sum()),
                selections=[{k:f['selections'][name][k] for k in ['arm','epoch','candidate']} for f in report['folds']]))
    return rows

def gate(seed):
    rows=summarize(seed);primary=[x for x in rows if x['arm']=='inner_selected']
    return all(x['difference']>.003 and x['paired_baseline_difference_95'][0]>0 and x['maximum_calibration_minus_held']<.10 and x['normal_false_images']<=x['baseline_normal_false_images'] for x in primary),rows

def run():
    prepare()
    for arm in ARMS:training(arm,42)
    validate(42);repeat,rows=gate(42)
    hw2.write_json(OUT/'repeat_gate.json',dict(repeat_seed123=repeat,rows=rows,adoption=base.ADOPTION,official_test_loaded=False))
    if repeat:
        for arm in ARMS:training(arm,123)
        validate(123)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run']);args=parser.parse_args()
    base.install_test_guard();torch.set_num_threads(4);cv2.setNumThreads(1)
    prepare() if args.command=='prepare' else run()

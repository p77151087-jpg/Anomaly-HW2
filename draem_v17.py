"""Joint official DRAEM networks on normal-only DAGM Class8 training images.

Full joint reconstruction/discrimination objective, not encoder transfer.
This is a bounded 100-epoch adaptation, not a 700-epoch paper reproduction.
Real Train weak masks select epoch/threshold only inside image-level folds.
"""
from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DEPS=ROOT/'.cache/draem17deps'
if DEPS.exists():sys.path.insert(0,str(DEPS))
sys.path.insert(0,str(ROOT/'reference/draem_official'))
import numpy as np
import cv2,imgaug as ia
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold,train_test_split
from model_unet import ReconstructiveSubNetwork,DiscriminativeSubNetwork
from data_loader import MVTecDRAEMTrainDataset
from loss import SSIM,FocalLoss
import hw2,optimize_hw2 as v2,unet_v14 as old,unet_ellipse_v16 as geometry

OUT=ROOT/'results/optimization_v17'
CACHE=ROOT/'.cache/draem17'
FOLD_SEEDS=(20261006,20261016)
THRESHOLDS=[.05,.10,.20,.35,.50,.65,.80,.90,.95]
VARIANTS=['draem_raw','draem_ellipse','draem_inner_selected']
CONFIG=dict(reconstruction_width=128,segmentation_width=64,input_channels=3,
    train_size=256,score_size=512,batch_size=8,steps_per_epoch=32,maximum_epochs=100,
    checkpoint_interval=10,learning_rate=.0001,scheduler_milestones=[80,90],scheduler_gamma=.2,
    training_seed=42,repeat_seed=123,precision='BF16 convolution training, FP32 loss and inference',
    optimizer='Adam, no weight decay',synthetic='Unmodified official DTD + rotated Perlin >0.5, blend beta in [0,0.8), 50% clean',
    real_defect_gradient_training=False,thresholds=THRESHOLDS,
    raw_postprocessing='None; resize probability from 256 to 512 using bilinear align_corners=False',
    ellipse_postprocessing='Inherited border8/closing3/area12; largest-mass binary moments; unit axes',
    workers=4,normal_training_count=800,validation_count=350)
ADOPTION=dict(minimum_gain_over_ae_geometry_each_split=.003,
    paired_95_lower_bound_above_zero=True,maximum_calibration_minus_held=.10,
    require_independent_initialization=True,normal_false_images_not_above_ae_geometry=True)
SOURCES=['draem_v17.py','scripts/check_round17.py','scripts/run_round17.py','scripts/prepare_draem17.py']
DEPENDENCIES=['hw2.py','optimize_hw2.py','unet_v14.py','unet_ellipse_v16.py','scripts/check_round7.py']
EXAMPLES=[0,3,200,225,300]

def sha(path):return old.sha(path)

def install_test_guard():
    forbidden=(ROOT/'data/Class8/Test').resolve()
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,Path)):
            p=Path(args[0]).resolve()
            if p==forbidden or forbidden in p.parents:raise RuntimeError('Round 17 forbids official Test access.')
    sys.addaudithook(audit)

# OpenCV's narrow-path imread is replaced only for Unicode-safe reading.
# Pixel decoding, channels and official augmentation remain unchanged.
def unicode_imread(path,flags=cv2.IMREAD_COLOR):
    resolved=Path(path).resolve();forbidden=(ROOT/'data/Class8/Test').resolve()
    if resolved==forbidden or forbidden in resolved.parents:raise RuntimeError('Round 17 forbids official Test access.')
    return cv2.imdecode(np.fromfile(path,dtype=np.uint8),flags)
cv2.imread=unicode_imread

class NormalDataset(MVTecDRAEMTrainDataset):
    def __init__(self,records):
        super().__init__('',str(CACHE/'dtd/images'),resize_shape=[256,256])
        self.image_paths=[str(ROOT/r['image']) for r in records]
        assert len(self.anomaly_source_paths)==5640
        assert all(not r['defective'] and r['mask'] is None for r in records)
    def __len__(self):return CONFIG['steps_per_epoch']*CONFIG['batch_size']

def worker_seed(worker_id):
    # Windows spawn unpickles augmenter instances without its process-local LUT.
    # Constructor rebuilds the original deterministic lookup table; no change to augmentation.
    ia.augmenters.AddToHueAndSaturation(0)
    seed=torch.initial_seed()%2**32;np.random.seed(seed);ia.seed(seed)
    cv2.setNumThreads(1)

def weights_init(m):
    if 'Conv' in m.__class__.__name__:m.weight.data.normal_(0.,.02)
    elif 'BatchNorm' in m.__class__.__name__:
        m.weight.data.normal_(1.,.02);m.bias.data.fill_(0.)

def models(seed):
    hw2.seed_everything(seed);ia.seed(seed)
    r=ReconstructiveSubNetwork(3,3,128).cuda();s=DiscriminativeSubNetwork(6,2,64).cuda()
    r.apply(weights_init);s.apply(weights_init)
    return r,s

def state(r,s):
    return dict(reconstruction={k:v.detach().cpu() for k,v in r.state_dict().items()},
                segmentation={k:v.detach().cpu() for k,v in s.state_dict().items()})

def parameter_digest(r,s):
    h=hashlib.sha256()
    for m in [r,s]:
        for p in m.parameters():h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def prepare():
    path=OUT/'input_protocol.json'
    if path.exists():
        p=v2.read(path);assert p['config']==CONFIG and p['adoption']==ADOPTION
        for n,d in p['source_sha256'].items():assert sha(ROOT/n)==d
        return p
    previous=v2.read(geometry.OUT/'verification.json');assert previous['passed'] and not previous['adopt_candidate']
    splits=v2.read(hw2.RESULTS/'splits.json');train=splits['train_normal'];val=splits['validation_normal']+splits['validation_defective']
    assert len(train)==800 and len(val)==350 and {r['image'] for r in train}.isdisjoint(r['image'] for r in val)
    assert all(not r['defective'] and r['mask'] is None for r in train)
    manifest=v2.read(ROOT/'reference/draem_official/manifest.json')
    for n,d in manifest['sha256'].items():assert sha(ROOT/'reference/draem_official'/n)==d
    dtd=v2.read(CACHE/'dtd_manifest.json');assert dtd['image_count']==5640
    p16=v2.read(geometry.OUT/'input_protocol.json')
    result=dict(config=CONFIG,adoption=ADOPTION,source_sha256={n:sha(ROOT/n) for n in SOURCES},
        dependency_sha256={n:sha(ROOT/n) for n in DEPENDENCIES},
        official_source_manifest=manifest,dtd_manifest_sha256=sha(CACHE/'dtd_manifest.json'),
        source_cache_sha256={n:sha(v2.CACHE/n) for n in ['images.npy','truth.npy']},
        training_images=[r['image'] for r in train],validation_images=[r['image'] for r in val],
        original_ae_sha256=p16['fixed_ae_checkpoint_sha256'],prior_unet_sha256=p16['previous_checkpoint_sha256'],
        reference_sha256={str(seed):sha(old.prior.OUT/'baseline'/f'validation_{seed}.json') for seed in FOLD_SEEDS},
        fold_seeds=list(FOLD_SEEDS),variants=VARIANTS,example_indices=EXAMPLES,
        official_test_loaded=False,official_test_evaluation_rounds=4,
        shared_training_explanation='All validation images are excluded from gradients; every fold shares the same normal-only 800-image model trajectory. Each fold independently selects a checkpoint, raw/ellipse rule and threshold using only its original 70-image inner validation subset; the 70-image outer held subset is never used in that choice. No outer retraining is needed because the gradient-training set is identical for all folds. Calibration-pool F1 is not training F1.',
        deviations_from_author_example=['DAGM Class8 grey replicated to 3 channels, rather than MVTec objects','100 epochs with 32 random replacement batches per epoch, rather than the author example 700 complete epochs','BF16 convolutions with FP32 losses rather than original all FP32','Bilinear upsample probabilities to score original 512 weak masks','Unicode-safe imdecode replaces imread; same decoded pixels; Windows workers rebuild original imgaug LUT','Checkpoint and threshold selection use Train weak labels within nested image folds; original paper commonly reports AUROC/AP'],
        description='Official unmodified full-width 69,048,579-parameter reconstruction and 28,374,146-parameter discrimination networks. Both updated by MSE+SSIM+FocalLoss with reconstruction undetached in concatenation. DTD texture and Perlin synthesis from official loader, normal-only gradient training, no AE residual caches. Fixed 100-epoch budget and ten checkpoint times. Primary inner-selected raw or fixed-unit moment ellipse; raw and ellipse are reported separately without outer cherry-picking. Historical validation reuse limits inference; repeat seed123 only if seed42 beats frozen AE geometry on both folds with confidence/gap/normal-FP gates.')
    hw2.write_json(path,result);return result

def candidate_list(variant):
    names=['draem_raw','draem_ellipse'] if variant=='draem_inner_selected' else [variant]
    return [dict(variant=n,threshold=t) for n in names for t in THRESHOLDS]

def prediction(p,c):
    if c['variant']=='draem_raw':return p>=c['threshold']
    assert c['variant']=='draem_ellipse'
    return geometry.prediction(p,dict(family='binary_moments',threshold=c['threshold'],component_policy='largest_mass',axis_scale=[1.,1.]))

@torch.inference_mode()
def probabilities(r,s,records):
    r.eval();s.eval();prob=[];mse=[]
    for start in range(0,len(records),8):
        images=[]
        for rec in records[start:start+8]:
            x=cv2.resize(cv2.imread(str(ROOT/rec['image'])),(256,256)).astype(np.float32)/255.
            images.append(x.transpose(2,0,1))
        x=torch.from_numpy(np.stack(images)).cuda();a=r(x);z=s(torch.cat([a,x],1))
        p=F.interpolate(z.softmax(1)[:,1:2],size=(512,512),mode='bilinear',align_corners=False)
        prob.extend(p[:,0].cpu().numpy());mse.extend((a-x).square().mean((1,2,3)).cpu().numpy())
    return np.stack(prob),np.asarray(mse,np.float64)

def counts_table(prob,truth):
    result=[]
    for c in candidate_list('draem_inner_selected'):
        counts=np.array([v2.direct_metrics(prediction(p,c),t) for p,t in zip(prob,truth)])
        result.append(dict(candidate=c,counts=counts.tolist()))
    return result

def training(seed):
    protocol=prepare();directory=OUT/f'seed{seed}';directory.mkdir(parents=True,exist_ok=True)
    if (directory/'history.json').exists():return
    splits=v2.read(hw2.RESULTS/'splits.json');train=splits['train_normal'];val=splits['validation_normal']+splits['validation_defective']
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r');r,s=models(seed)
    initial=parameter_digest(r,s);optimizer=torch.optim.Adam([*r.parameters(),*s.parameters()],lr=CONFIG['learning_rate'])
    scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,CONFIG['scheduler_milestones'],gamma=.2)
    loader=DataLoader(NormalDataset(train),batch_size=8,num_workers=CONFIG['workers'],persistent_workers=True,
        worker_init_fn=worker_seed,generator=torch.Generator().manual_seed(seed+987),pin_memory=True)
    ssim=SSIM();focal=FocalLoss();history=[];digest=hashlib.sha256();start=time.time()
    for epoch in range(1,CONFIG['maximum_epochs']+1):
        r.train();s.train();totals=np.zeros(3)
        for batch in loader:
            assert batch['idx'].min()>=0 and batch['idx'].max()<800
            digest.update(batch['idx'].numpy().tobytes());digest.update(batch['anomaly_mask'].numpy().tobytes())
            clean=batch['image'].cuda(non_blocking=True);aug=batch['augmented_image'].cuda(non_blocking=True);mask=batch['anomaly_mask'].cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                rec=r(aug);logits=s(torch.cat([rec,aug],1))
            losses=[F.mse_loss(rec.float(),clean),ssim(rec.float(),clean),focal(logits.float().softmax(1),mask)]
            loss=sum(losses);assert torch.isfinite(loss);loss.backward();optimizer.step()
            totals+=np.array([float(v.detach()) for v in losses])
        scheduler.step();row=dict(epoch=epoch,losses=(totals/CONFIG['steps_per_epoch']).tolist(),sampling_sha256=digest.hexdigest())
        if epoch%CONFIG['checkpoint_interval']==0:
            prob,mse=probabilities(r,s,val);table=counts_table(prob,truth)
            checkpoint=directory/f'epoch{epoch}.pt'
            saved=state(r,s);saved.update(epoch=epoch,seed=seed,initial_parameters_sha256=initial,
                config=CONFIG,source_sha256=sha(__file__),input_protocol_sha256=sha(OUT/'input_protocol.json'),
                training_images=protocol['training_images'],sampling_sha256=digest.hexdigest())
            torch.save(saved,checkpoint);del saved
            np.save(directory/f'epoch{epoch}_prob.npy',prob)
            hw2.write_json(directory/f'epoch{epoch}_table.json',dict(epoch=epoch,seed=seed,candidates=table,
                probability_sha256=hashlib.sha256(prob.tobytes()).hexdigest(),normal_validation_mse=mse[:200].tolist(),
                checkpoint_sha256=sha(checkpoint),source_sha256=sha(__file__)))
            row['normal_validation_mse']=float(mse[:200].mean())
            print(dict(seed=seed,checkpoint=epoch,losses=row['losses'],normal_validation_mse=row['normal_validation_mse'],seconds=round(time.time()-start,1)),flush=True)
        elif epoch%5==0:print(dict(seed=seed,epoch=epoch,losses=row['losses'],seconds=round(time.time()-start,1)),flush=True)
        history.append(row);hw2.write_json(directory/'progress.json',dict(seed=seed,epochs_finished=epoch,history=history))
    final_digest=parameter_digest(r,s)
    assert initial!=final_digest
    normal_prob,train_mse=probabilities(r,s,train)
    # Train-normal probabilities do not enter checkpoint or threshold selection.
    hw2.write_json(directory/'normal_reconstruction.json',dict(epoch=100,training_mse=train_mse.tolist(),
        validation_mse=mse[:200].tolist(),train_mean=float(train_mse.mean()),validation_mean=float(mse[:200].mean()),
        relative_gap=float(mse[:200].mean()/train_mse.mean()-1)))
    hw2.write_json(directory/'history.json',dict(seed=seed,initial_parameters_sha256=initial,final_parameters_sha256=final_digest,
        epochs=100,gradient_steps=3200,history=history,source_sha256=sha(__file__),official_test_loaded=False))
    del r,s,optimizer,loader,normal_prob;torch.cuda.empty_cache()

def validate(training_seed):
    directory=OUT/f'seed{training_seed}';labels=np.r_[np.zeros(200,int),np.ones(150,int)]
    tables=[v2.read(directory/f'epoch{epoch}_table.json') for epoch in range(10,101,10)]
    for fold_seed in FOLD_SEEDS:
        report=dict(training_seed=training_seed,fold_seed=fold_seed,source_sha256=sha(__file__),
            input_protocol_sha256=sha(OUT/'input_protocol.json'),official_test_loaded=False,folds=[])
        pooled={name:np.zeros((350,4),np.int64) for name in VARIANTS}
        for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=fold_seed).split(np.arange(350),labels)):
            a,b=train_test_split(fit,test_size=.25,random_state=fold_seed+fold,stratify=labels[fit]);selections={}
            for variant in VARIANTS:
                candidates=[]
                for t in tables:
                    for row in t['candidates']:
                        if variant!='draem_inner_selected' and row['candidate']['variant']!=variant:continue
                        c=np.asarray(row['counts'],np.int64)
                        candidates.append(dict(epoch=t['epoch'],candidate=row['candidate'],inner_counts=c[b].tolist(),inner_f1=hw2.confusion_metrics(*c[b].sum(0))['f1']))
                choice=max(candidates,key=lambda x:x['inner_f1'])
                t=next(t for t in tables if t['epoch']==choice['epoch']);row=next(r for r in t['candidates'] if r['candidate']==choice['candidate']);c=np.asarray(row['counts'],np.int64)
                choice.update(checkpoint=f"seed{training_seed}/epoch{choice['epoch']}.pt",checkpoint_sha256=t['checkpoint_sha256'],
                    fitting_counts=c[fit].tolist(),held_out_counts=c[held].tolist(),
                    fitting=hw2.confusion_metrics(*c[fit].sum(0)),held_out=hw2.confusion_metrics(*c[held].sum(0)),
                    inner_candidate_scores=[dict(epoch=x['epoch'],candidate=x['candidate'],f1=x['inner_f1']) for x in candidates])
                pooled[variant][held]=c[held];selections[variant]=choice
            report['folds'].append(dict(fold=fold,fitting_indices=fit.tolist(),held_out_indices=held.tolist(),inner_fitting_indices=a.tolist(),inner_validation_indices=b.tolist(),selections=selections))
        report['out_of_fold']={name:hw2.confusion_metrics(*c.sum(0)) for name,c in pooled.items()}
        hw2.write_json(directory/f'validation_{fold_seed}.json',report)
        print(dict(seed=training_seed,fold_seed=fold_seed,f1={n:m['f1'] for n,m in report['out_of_fold'].items()}),flush=True)

def repeat_gate():
    from scripts.check_round7 import paired
    rows=[]
    for seed in FOLD_SEEDS:
        report=v2.read(OUT/'seed42'/f'validation_{seed}.json');base=v2.read(old.prior.OUT/'baseline'/f'validation_{seed}.json')
        a=np.zeros((350,4),np.int64);b=np.zeros_like(a)
        for f in base['folds']:a[f['held_out_indices']]=f['held_out_counts']
        for f in report['folds']:b[f['held_out_indices']]=f['selections']['draem_inner_selected']['held_out_counts']
        gap=max(f['selections']['draem_inner_selected']['fitting']['f1']-f['selections']['draem_inner_selected']['held_out']['f1'] for f in report['folds'])
        row=dict(fold_seed=seed,gain=hw2.confusion_metrics(*b.sum(0))['f1']-hw2.confusion_metrics(*a.sum(0))['f1'],
            paired_95=paired(a,b),maximum_calibration_minus_held=gap,normal_fp=int((b[:200,1]>0).sum()),baseline_normal_fp=int((a[:200,1]>0).sum()))
        rows.append(row)
    repeat=all(r['gain']>.003 and r['paired_95'][0]>0 and r['maximum_calibration_minus_held']<.10 and r['normal_fp']<=r['baseline_normal_fp'] for r in rows)
    hw2.write_json(OUT/'repeat_gate.json',dict(repeat_seed123=repeat,adoption=ADOPTION,rows=rows,official_test_loaded=False));return repeat

def run():
    prepare();training(42);validate(42)
    if repeat_gate():training(123);validate(123)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run']);args=parser.parse_args()
    install_test_guard();torch.set_num_threads(4);cv2.setNumThreads(1)
    if args.command=='prepare':prepare()
    else:run()

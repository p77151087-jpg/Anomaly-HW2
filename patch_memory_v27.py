"""Frozen ImageNet local patch memory, normal-only fitting and nested Train validation.

PatchCore-inspired random balanced memory; not a reproduction of its coreset,
backbone, reweighting or benchmark. No official Test access is allowed.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import resnet18
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits
import feature_ae_v26 as previous

base=previous.base; hw2=previous.hw2; v2=previous.v2; multi=previous.multi
ROOT=hw2.ROOT; OUT=hw2.RESULTS/'optimization_v27'; CACHE=ROOT/'.cache/patch_memory_v27'
WEIGHTS=CACHE/'resnet18-f37072fd.pth'
WEIGHT_SHA='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
SEEDS=(42,123); FOLDS=previous.FOLDS; INNER=2720; INNER_REPLICATION=22720
ORIGINAL=previous.ORIGINAL; ARMS=previous.ARMS
sha=base.sha; components=base.components; fit_models=base.fit_models
counts=base.counts; paired=base.paired; export_models=base.export_models; restore_models=base.restore_models
SOURCES=['patch_memory_v27.py','qa/preflight_patch27.py','scripts/check_round27.py','scripts/run_round27.py']
DEPS=previous.DEPS+['feature_ae_v26.py','scripts/check_round26.py']
SETTINGS=dict(backbone='torchvision ResNet18 ImageNet1K_V1 frozen eval FP32',
    preprocessing='512x512 grayscale repeated to RGB; ImageNet mean/std; no resize/crop',
    features='layer1 64x128x128 and layer2 128x64x64; avgpool3 stride1 padding1 then bilinear align_corners=False concat192x128x128',
    statistics='64 positions/image, interior2, seed2700+index; float64 moments of800 normal training images; std floor0.001',
    memory='8 of those64 positions per each800 normal image, chosen without replacement using bankseed;6400x192 standardized vectors; random balanced subset, no greedy coreset',
    distance='RMS Euclidean nearest normal patch in all6400 memory entries; FP32 matrix multiply with TF32 disabled; chunk2048',
    leave_image_out='128 original fitting normal probes exclude every bank vector from their own image; no validation image in bank',
    calibration='Bilinear distance upsample to512; tail excess above global q99 of128 leave-image-out fitting normal maps, interior8 every4; q99.9 excess scaled to original RMS3 q99.9; no validation fitting',
    blending=[0.,.1,1.],normal_probe_gap='held200 mean raw distance / fitting128 leave-image-out mean raw distance -1; gate absolute value<0.10')
GATES=dict(minimum_gain=.003,all_four_bank_partition_combinations=True,paired_lower_positive=True,
    maximum_fit_minus_held=.10,maximum_absolute_normal_distance_gap_ratio=.10,no_more_normal_false_images=True)

def guard():
    forbidden=(ROOT/'data/Class8/Test').resolve()
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,Path)):
            try:p=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
            except (ValueError,OSError):return
            if p==forbidden or forbidden in p.parents:raise RuntimeError('Round27 forbids official Test access.')
    sys.addaudithook(audit)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True); CACHE.mkdir(parents=True,exist_ok=True); path=OUT/'input_protocol.json'
    if path.exists():
        p=v2.read(path)
        for n,h in {**p['source_sha256'],**p['dependency_sha256'],**p['input_sha256']}.items():assert sha(ROOT/n)==h,n
        assert p['settings']==SETTINGS and p['arms']==ARMS and p['gates']==GATES
        return p
    splits=v2.read(hw2.RESULTS/'splits.json'); train=splits['train_normal']; val=splits['validation_normal']+splits['validation_defective']
    assert len(train)==800 and len(val)==350 and all(not x['defective'] and not x['mask'] for x in train)
    assert {x['image'] for x in train}.isdisjoint(x['image'] for x in val)
    prior=v2.read(previous.OUT/'verification.json');assert prior['passed'] and prior['input_protocol_sha256']==sha(previous.OUT/'input_protocol.json')
    assert sha(WEIGHTS)==WEIGHT_SHA
    old=v2.read(previous.OUT/'input_protocol.json')
    for n,h in {**old['source_sha256'],**old['dependency_sha256'],**old['input_sha256']}.items():assert sha(ROOT/n)==h,n
    extra=[previous.OUT/'verification.json',previous.OUT/'input_protocol.json',WEIGHTS]
    p=dict(source_sha256={n:sha(ROOT/n) for n in SOURCES},dependency_sha256={n:sha(ROOT/n) for n in DEPS},
        input_sha256={**old['input_sha256'],**{x.relative_to(ROOT).as_posix():sha(x) for x in extra}},
        settings=SETTINGS,arms=ARMS,gates=GATES,bank_seeds=list(SEEDS),fold_seeds=list(FOLDS),inner_seed=INNER,replication_inner_seed=INNER_REPLICATION,
        geometry_config=old['geometry_config'],training_images=[x['image'] for x in train],validation_images=[x['image'] for x in val],
        normal_calibration_images=[x['image'] for x in train[:128]],
        technical_reference='https://arxiv.org/abs/2106.08265',weight_url='https://download.pytorch.org/models/resnet18-f37072fd.pth',
        adaptation='Frozen pretrained early ResNet18 features, standardized channels, balanced random bank6400, RMS nearest distance and normal-tail calibration; not full PatchCore or a claim of paper-level performance.',
        nested='Two memory seeds times two outer5fold280/70 partitions. Inner210/70 chooses original,90/10blend or100%feature. Frozen-spec geometry refit280, score70. Fixed-arm outer results are diagnostics. Only if all4 primary pass, repeat inner22720.',
        official_test_loaded=False,official_test_evaluation_rounds=5,neural_training=False,
        limitations='Same350 Train validation pool reused extensively; overlapping partitions and paired bootstrap omit adaptive search/fold dependence. Geometry uses fitting-only weak elliptical labels, so whole pipeline is not unsupervised. Leave-image-out excludes bank identity only, not normalizer statistics. Bank seed is sampling variability, not an independently trained network.')
    hw2.write_json(path,p);return p

def load_encoder(device):
    assert sha(WEIGHTS)==WEIGHT_SHA
    model=resnet18(weights=None);model.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True));model.eval().to(device)
    for p in model.parameters():p.requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    return model

@torch.inference_mode()
def features(model,x):
    mean=x.new_tensor([.485,.456,.406])[None,:,None,None];std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    z=(x.repeat(1,3,1,1)-mean)/std
    z=model.maxpool(model.relu(model.bn1(model.conv1(z))));a=model.layer1(z);b=model.layer2(a)
    a=F.avg_pool2d(a,3,1,1);b=F.avg_pool2d(b,3,1,1)
    return torch.cat([a,F.interpolate(b,size=(128,128),mode='bilinear',align_corners=False)],1)

def sample_indices(i):
    yy,xx=np.mgrid[2:126,2:126]
    return np.random.default_rng(2700+i).choice((yy*128+xx).ravel(),64,replace=False)

def build_memory():
    prepare();path=OUT/'memory.json'
    if path.exists():
        for n,h in v2.read(path)['sha256'].items():assert sha(CACHE/n)==h,n
        return
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');encoder=load_encoder(device);before=base.controls.weights_sha(encoder.state_dict())
    splits=v2.read(hw2.RESULTS/'splits.json');records=splits['train_normal']
    samples=np.lib.format.open_memmap(CACHE/'normal_samples.npy',mode='w+',dtype=np.float32,shape=(800,64,192))
    for start in range(0,800,4):
        images,_=hw2.load_arrays(records[start:start+4],512,masks=False);f=features(encoder,torch.from_numpy(images).to(device)).cpu().numpy()
        for k in range(len(images)):samples[start+k]=f[k].reshape(192,-1)[:,sample_indices(start+k)].T
        if start%200==0:print(dict(normal_feature_images=start+4),flush=True)
    samples.flush();flat=np.asarray(samples,dtype=np.float64).reshape(-1,192);mean=flat.mean(0);std=flat.std(0).clip(.001)
    hw2.write_json(CACHE/'normalizer.json',dict(mean=mean.tolist(),std=std.tolist(),images=800,positions=51200));del flat
    normalized=((samples-mean.astype(np.float32))/std.astype(np.float32)).astype(np.float32)
    names=['normal_samples.npy','normalizer.json']
    for seed in SEEDS:
        rng=np.random.default_rng(seed);choices=np.stack([rng.choice(64,8,replace=False) for _ in range(800)])
        bank=normalized[np.arange(800)[:,None],choices].reshape(6400,192)
        np.savez(CACHE/f'bank{seed}.npz',bank=bank,owner=np.repeat(np.arange(800),8),choices=choices);names.append(f'bank{seed}.npz')
    assert before==base.controls.weights_sha(encoder.state_dict()) and all(p.grad is None for p in encoder.parameters())
    hw2.write_json(path,dict(sha256={n:sha(CACHE/n) for n in names},frozen_encoder_state_sha256=before,images=800,patches_per_image=8,bank_size=6400,official_test_loaded=False))
    del encoder;torch.cuda.empty_cache()

def standardize(f):
    stat=v2.read(CACHE/'normalizer.json')
    return (f.permute(0,2,3,1)-f.new_tensor(stat['mean']))/f.new_tensor(stat['std'])

@torch.inference_mode()
def nearest(q,bank,owner=None,excluded=None):
    """RMS Euclidean distance; an image probe may exclude all its own bank patches."""
    output=[];norm=bank.square().sum(1)[None]
    for part in q.split(2048):
        square=part.square().sum(1)[:,None]+norm-2*part@bank.T
        if excluded is not None:square[:,owner==excluded]=torch.inf
        output.append((square.min(1).values.clamp_min(0)/bank.shape[1]).sqrt())
    return torch.cat(output)

@torch.inference_mode()
def raw_map(z,bank,owner,excluded=None):
    d=nearest(z.reshape(-1,192),bank,owner,excluded).reshape(1,1,128,128)
    return F.interpolate(d,size=(512,512),mode='bilinear',align_corners=False)[0,0]

def score_maps():
    prepare();meta=OUT/'scores.json'
    if meta.exists():
        for n,h in v2.read(meta)['sha256'].items():assert sha(CACHE/n)==h,n
        return
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');encoder=load_encoder(device);before=base.controls.weights_sha(encoder.state_dict())
    banks={s:np.load(CACHE/f'bank{s}.npz') for s in SEEDS}
    tensors={s:(torch.from_numpy(banks[s]['bank']).to(device),torch.from_numpy(banks[s]['owner']).to(device)) for s in SEEDS}
    normal=np.load(base.NORMAL_SOURCE/'normal_images.npy',mmap_mode='r');val=np.load(v2.CACHE/'images.npy',mmap_mode='r');names=[]
    for group,images in [('normal_loo',normal),('validation',val)]:
        arrays={s:np.lib.format.open_memmap(CACHE/f'{group}_{s}.npy',mode='w+',dtype=np.float32,shape=images.shape) for s in SEEDS}
        for start in range(0,len(images),2):
            z=standardize(features(encoder,torch.from_numpy(np.array(images[start:start+2,None])).to(device)))
            for k in range(len(z)):
                for s in SEEDS:arrays[s][start+k]=raw_map(z[k],*tensors[s],start+k if group=='normal_loo' else None).cpu().numpy()
            if start%50==0:print(dict(score_group=group,images=start+len(z)),flush=True)
        for s in SEEDS:arrays[s].flush();names.append(f'{group}_{s}.npy')
    rs=np.load(base.NORMAL_SOURCE/'normal_residuals.npy',mmap_mode='r');pixel=np.concatenate([base.base_score([r[i] for r in rs])[8:-8:4,8:-8:4].ravel() for i in range(128)])
    records=[];samples=np.load(CACHE/'normal_samples.npy',mmap_mode='r');stat=v2.read(CACHE/'normalizer.json')
    for s in SEEDS:
        fit=np.load(CACHE/f'normal_loo_{s}.npy',mmap_mode='r');held=np.load(CACHE/f'validation_{s}.npy',mmap_mode='r')
        flat=np.asarray(fit[:,8:-8:4,8:-8:4]).ravel();offset=float(np.quantile(flat,.99));q=float(np.quantile(flat,.999));scale=float(np.quantile(pixel,.999)/(q-offset));assert q>offset and np.isfinite(scale)
        normal_mean=float(held[:200,8:-8:4,8:-8:4].mean(dtype=np.float64));fit_mean=float(flat.mean(dtype=np.float64));gap=normal_mean/fit_mean-1
        probes=(np.asarray(samples[:128])-np.asarray(stat['mean'],np.float32))/np.asarray(stat['std'],np.float32);self_d=[];loo_d=[]
        for i in range(128):
            query=torch.from_numpy(probes[i]).to(device);self_d.extend(nearest(query,*tensors[s]).cpu().tolist());loo_d.extend(nearest(query,*tensors[s],i).cpu().tolist())
        record=dict(bank_seed=s,tail_offset_q99=offset,raw_q999=q,normalizer=scale,fit_loo_mean=fit_mean,held_normal_mean=normal_mean,normal_distance_gap_ratio=gap,
            sampled_self_mean=float(np.mean(self_d)),sampled_loo_mean=float(np.mean(loo_d)),bank_sha256=sha(CACHE/f'bank{s}.npz'),official_test_loaded=False)
        records.append(record);hw2.write_json(OUT/f'score_{s}.json',record)
    assert before==base.controls.weights_sha(encoder.state_dict()) and all(p.grad is None for p in encoder.parameters())
    hw2.write_json(meta,dict(sha256={n:sha(CACHE/n) for n in names},frozen_encoder_state_sha256=before,records=records,official_test_loaded=False))
    del encoder;torch.cuda.empty_cache()

def fused(pixel,raw,record,weight):
    result=(1-weight)*pixel+weight*record['normalizer']*np.maximum(raw-record['tail_offset_q99'],0)
    result[:8]=result[-8:]=0;result[:,:8]=result[:,-8:]=0
    return result

def extract(seed):
    prepare();labels=v2.read(ORIGINAL/'validation_components.json');pix=np.load(v2.CACHE/'ensemble.npy',mmap_mode='r')
    a,b=[np.load(v2.CACHE/f'denoise_seed{s}.npy',mmap_mode='r') for s in SEEDS];maps=np.load(CACHE/f'validation_{seed}.npy',mmap_mode='r');record=v2.read(OUT/f'score_{seed}.json')
    for arm in ARMS:
        path=OUT/f"components_{seed}_{arm['index']}.json"
        if path.exists():continue
        entries=[]
        for i,old in enumerate(labels):
            found=components(fused(v2.score_map(pix[i],'squared',3,8),maps[i],record,arm['weight']),(a[i]+b[i])/2)
            e=dict(image=old['image'],defective=old['defective'],components=found)
            if 'label_geometry' in old:
                e['label_geometry']=old['label_geometry']
                if found:e['diagnostic_nearest_component']=int(np.argmin([np.linalg.norm(np.asarray(c['center'])-old['label_geometry']['center']) for c in found]))
            entries.append(e)
        hw2.write_json(path,entries)
        if arm['index']==0:assert entries==labels,'Original component drift'

def validate(seed,fs,inner=INNER):
    p=prepare();path=OUT/f'validation_{seed}_{fs}_{inner}.json'
    if path.exists():return
    entries=[v2.read(OUT/f'components_{seed}_{j}.json') for j in range(3)];original=entries[0]
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r');labels=np.array([e['defective'] for e in original]);cfg=p['geometry_config']
    report=dict(bank_seed=seed,fold_seed=fs,inner_seed=inner,input_protocol_sha256=sha(OUT/'input_protocol.json'),folds=[],official_test_loaded=False)
    for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=fs).split(original,labels)):
        a,b=train_test_split(fit,test_size=.25,stratify=labels[fit],random_state=inner+fold);history=[];rows=[]
        for j in range(3):
            model=fit_models(entries[j],a,cfg);c=counts(entries[j],truth,b,model,cfg)
            history.append(dict(candidate_index=j,inner_counts=c.tolist(),inner_f1=hw2.confusion_metrics(*c.sum(0))['f1'],models=export_models(model)))
        selected=max(history,key=lambda x:x['inner_f1'])['candidate_index']
        for j in range(3):
            model=fit_models(entries[j],fit,cfg);hc=counts(entries[j],truth,held,model,cfg);fc=counts(entries[j],truth,fit,model,cfg)
            rows.append(dict(candidate_index=j,held_out_counts=hc.tolist(),fitting_counts=fc.tolist(),held_out=hw2.confusion_metrics(*hc.sum(0)),fitting=hw2.confusion_metrics(*fc.sum(0)),models=export_models(model)))
        report['folds'].append(dict(fold=fold,fitting_indices=fit.tolist(),held_out_indices=held.tolist(),inner_fitting_indices=a.tolist(),inner_validation_indices=b.tolist(),inner_history=history,selected_index=selected,candidates=rows,original_counts=rows[0]['held_out_counts'],original_models=rows[0]['models']))
        hw2.write_json(OUT/f'progress_{seed}_{fs}_{inner}.json',report);print(dict(bank_seed=seed,partition=fs,fold=fold,selected_arm=selected,held_f1=rows[selected]['held_out']['f1']),flush=True)
    hw2.write_json(path,report)

def summaries(inner=INNER):
    rows=[]
    for seed in SEEDS:
        gap=v2.read(OUT/f'score_{seed}.json')['normal_distance_gap_ratio']
        for fs in FOLDS:
            report=v2.read(OUT/f'validation_{seed}_{fs}_{inner}.json');original=np.zeros((350,4),np.int64)
            for fold in report['folds']:original[fold['held_out_indices']]=fold['original_counts']
            for arm in ['primary',0,1,2]:
                cc=np.zeros_like(original);gaps=[];selected=[]
                for f in report['folds']:
                    j=f['selected_index'] if arm=='primary' else arm;c=f['candidates'][j];cc[f['held_out_indices']]=c['held_out_counts'];gaps.append(c['fitting']['f1']-c['held_out']['f1']);selected.append(j)
                metric=hw2.confusion_metrics(*cc.sum(0));of=hw2.confusion_metrics(*original.sum(0))['f1']
                rows.append(dict(arm=str(arm),bank_seed=seed,fold_seed=fs,inner_seed=inner,held_out=metric,original_f1=of,difference_original=metric['f1']-of,
                    paired_original_95=paired(original,cc),maximum_fit_minus_held=max(gaps),selected_indices=selected,normal_false_images=int(np.sum(cc[:200,1]>0)),
                    original_normal_false_images=int(np.sum(original[:200,1]>0)),normal_distance_gap_ratio=gap))
    return rows

def gate(rows):
    primary=[r for r in rows if r['arm']=='primary'];assert len(primary)==4
    return all(r['difference_original']>.003 and r['paired_original_95'][0]>0 and r['maximum_fit_minus_held']<.10 and abs(r['normal_distance_gap_ratio'])<.10 and r['normal_false_images']<=r['original_normal_false_images'] for r in primary)

def run():
    prepare();build_memory();score_maps()
    for seed in SEEDS:
        extract(seed)
        for fs in FOLDS:validate(seed,fs)
    rows=summaries();passed=gate(rows);hw2.write_json(OUT/'summary.json',dict(rows=rows,first_gate_passed=passed,official_test_loaded=False))
    if passed:
        for seed in SEEDS:
            for fs in FOLDS:validate(seed,fs,INNER_REPLICATION)
        rows=summaries(INNER_REPLICATION);hw2.write_json(OUT/'replication_summary.json',dict(rows=rows,gate_passed=gate(rows),official_test_loaded=False))
    print(dict(first_gate_passed=passed),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','run']);args=parser.parse_args();guard();hw2.seed_everything(42)
    with threadpool_limits(2):
        if args.command=='prepare':prepare()
        else:run()

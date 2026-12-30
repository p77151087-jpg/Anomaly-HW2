"""Frozen spatial encoder plus normal-only small feature AE, nested Train validation."""
from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import fourier_v25 as prior

base=prior.base;hw2=prior.hw2;v2=prior.v2;multi=prior.multi;v4=prior.v4
ROOT=hw2.ROOT;OUT=hw2.RESULTS/'optimization_v26';CACHE=ROOT/'.cache/feature_ae_v26'
ORIGINAL=base.ORIGINAL;SEEDS=(42,123);FOLDS=prior.FOLDS;INNER=2620;INNER_REPLICATION=22620
EPOCHS=20;SAMPLES=512;CHANNELS=96;BATCH=4096
ARMS=[dict(index=0,weight=0.,name='original_pixel'),dict(index=1,weight=.1,name='pixel90_feature10'),dict(index=2,weight=1.,name='feature_only')]
SETTINGS=dict(layers=[8,12],channels=[32,64],grid=[128,128],align_corners=False,
    sample_count=512,sample_interior=2,sample_seed=2600,validation_seed_offset=10000,
    normalizer='float64 channel moments of sampled positions in all800 training normals; std floor0.001',
    network=[96,48,16,48,96],activation='LeakyReLU0.2; linear output',learning_rate=.001,weight_decay=.0001,
    batch_size=BATCH,epochs=EPOCHS,precision='FP32 frozen encoder and feature AE',
    score='sqrt(bilinear upsample of mean squared standardized-channel feature error); zero border8',
    calibration='First128 original training normal images only; q99.9 ratio of original RMS3 score to feature score, interior8 sampled every4 pixels')
GATES=dict(base.GATES)
SOURCES=['feature_ae_v26.py','qa/preflight_feature26.py','scripts/check_round26.py','scripts/run_round26.py']
DEPS=prior.DEPS+['fourier_v25.py','scripts/check_round25.py','qa/preflight_fourier25.py']
sha=base.sha;fit_models=base.fit_models;export_models=base.export_models;restore_models=base.restore_models
counts=base.counts;paired=base.paired;components=base.components
def directory(seed):return OUT/f'feature_seed{seed}'

def guard():
    forbidden=(ROOT/'data/Class8/Test').resolve()
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,Path)):
            try:p=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
            except (ValueError,OSError):return
            if p==forbidden or forbidden in p.parents:raise RuntimeError('Round26 forbids official Test access.')
    sys.addaudithook(audit)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True);path=OUT/'input_protocol.json'
    if path.exists():
        p=v2.read(path)
        for n,h in {**p['source_sha256'],**p['dependency_sha256'],**p['input_sha256']}.items():assert sha(ROOT/n)==h,n
        assert p['settings']==SETTINGS and p['arms']==ARMS and p['gates']==GATES
        return p
    splits=v2.read(hw2.RESULTS/'splits.json');training=splits['train_normal'];validation=splits['validation_normal']+splits['validation_defective']
    assert len(training)==800 and len(validation)==350 and all(not r['defective'] and not r['mask'] for r in training)
    assert {r['image'] for r in training}.isdisjoint(r['image'] for r in validation)
    old=v2.read(prior.OUT/'verification.json');assert old['passed'] and old['input_protocol_sha256']==sha(prior.OUT/'input_protocol.json')
    for n,h in old['source_sha256'].items():assert sha(ROOT/n)==h,n
    frozen=v2.read(v4.OUT/'frozen_selection.json')
    for n,h in frozen['checkpoint_sha256'].items():assert sha(hw2.RESULTS/n)==h,n
    inputs=[hw2.RESULTS/'splits.json',v4.OUT/'frozen_selection.json',prior.OUT/'verification.json',prior.OUT/'input_protocol.json',
        ORIGINAL/'validation_components.json',*[ORIGINAL/f'validation_{fs}.json' for fs in FOLDS],
        *[v2.CACHE/n for n in ['images.npy','truth.npy','ensemble.npy','denoise_seed42.npy','denoise_seed123.npy']],
        *[hw2.RESULTS/n for n in frozen['checkpoint_sha256']],base.NORMAL_SOURCE/'normal_images.npy',base.NORMAL_SOURCE/'normal_residuals.npy',
        *[ROOT/r['image'] for r in training]]
    p=dict(source_sha256={n:sha(ROOT/n) for n in SOURCES},dependency_sha256={n:sha(ROOT/n) for n in DEPS},
        input_sha256={x.relative_to(ROOT).as_posix():sha(x) for x in inputs},settings=SETTINGS,arms=ARMS,gates=GATES,
        training_seeds=list(SEEDS),fold_seeds=list(FOLDS),inner_seed=INNER,replication_inner_seed=INNER_REPLICATION,
        geometry_config=frozen['config'],original_checkpoint_sha256=frozen['checkpoint_sha256'],
        training_images=[r['image'] for r in training],validation_images=[r['image'] for r in validation],
        normal_calibration_images=[r['image'] for r in training[:128]],
        training='Frozen original Compact AE best.pt encoder; stage2 and alignedstage3 features. Small pointwise MLP featureAE trained only on512 sampled positions per each800 normal image; two seeds,AdamW .001,weightdecay.0001,batch4096,20fixedepochs. No validation gradients or checkpoint selection.',
        nested='Inner210/70 chooses original,90/10blend or feature-only; refit frozen-spec geometry onouter280,scoreouter70. Two fivefold partitions times2featureAE initializations. Original control must reproduce historical per-image counts exactly.',
        inference='Spatial feature maps preserved at128x128 then512x512. Per-channel normalization and score scaling use only neural-training normals. All extraction and geometry hyperparameters remain fixed.',
        replication='Onlyifall4primarycomparisons pass,repeat inner22620. Fixedarmoutermaximumisdiagnostic only. No official Test.',
        technical_reference='https://arxiv.org/abs/2012.07122',adaptation='Lecture-inspired frozen existing encoder and tiny pointwise featureAE; not a reproduction of DFR pretrained backbone, feature scales or architecture.',
        official_test_loaded=False,official_test_evaluation_rounds=5,
        limitations='Same350 Train validation pool reused extensively; two partitions overlap and bootstrap omits adaptive selection and fold dependence. Geometry uses fitting-only weak elliptical labels. Training/calibration samples come from original800 fitting normals, not fresh independent data. Normal feature reconstruction gaps cannot exclude segmentation/validation overfitting.')
    hw2.write_json(path,p);return p

def load_encoder(device):
    state=torch.load(hw2.RESULTS/'compact_fullres/best.pt',map_location='cpu',weights_only=True)
    model=hw2.build_model(hw2.Config(**state['config'])).to(device);model.load_state_dict(state['state_dict']);model.eval()
    for q in model.parameters():q.requires_grad_(False)
    return model

@torch.no_grad()
def features(model,x):
    a=model.encoder[:8](x);b=model.encoder[8:12](a)
    return torch.cat([a,F.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False)],1)

def sample_indices(index,validation=False):
    yy,xx=np.mgrid[2:126,2:126];flat=(yy*128+xx).ravel()
    return np.random.default_rng(2600+index+(10000 if validation else 0)).choice(flat,SAMPLES,replace=False)

def sampled(f,index,validation=False):return f.permute(1,2,0).reshape(-1,96)[torch.as_tensor(sample_indices(index,validation),device=f.device)].cpu().numpy()

def build_features():
    prepare();meta=OUT/'feature_cache.json'
    if meta.exists():
        for n,h in v2.read(meta)['sha256'].items():assert sha(CACHE/n)==h,n
        return
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');encoder=load_encoder(device);initial=base.controls.weights_sha(encoder.state_dict())
    splits=v2.read(hw2.RESULTS/'splits.json');training,_=hw2.load_arrays(splits['train_normal'],512,masks=False)
    validation=np.load(v2.CACHE/'images.npy',mmap_mode='r')
    for group,images,is_val in [('training',training[:,0],False),('validation',validation,True)]:
        dst=np.lib.format.open_memmap(CACHE/f'{group}_samples.npy',mode='w+',dtype=np.float32,shape=(len(images),SAMPLES,CHANNELS))
        for start in range(0,len(images),4):
            x=torch.from_numpy(np.array(images[start:start+4,None])).to(device);f=features(encoder,x)
            for k in range(len(x)):dst[start+k]=sampled(f[k],start+k,is_val)
        dst.flush();print(dict(feature_samples=group,images=len(images)),flush=True)
    x=np.load(CACHE/'training_samples.npy',mmap_mode='r');mean=x.mean(axis=(0,1),dtype=np.float64)
    second=np.mean(np.square(np.asarray(x,dtype=np.float64)),axis=(0,1));std=np.sqrt(np.maximum(second-mean*mean,0)).clip(.001)
    hw2.write_json(CACHE/'normalizer.json',dict(mean=mean.tolist(),std=std.tolist(),training_images=800,positions=409600))
    assert initial==base.controls.weights_sha(encoder.state_dict())
    hw2.write_json(meta,dict(sha256={n:sha(CACHE/n) for n in ['training_samples.npy','validation_samples.npy','normalizer.json']},frozen_encoder_state_sha256=initial,official_test_loaded=False))
    del encoder,training;torch.cuda.empty_cache()

class FeatureAE(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(96,48),nn.LeakyReLU(.2),nn.Linear(48,16),nn.LeakyReLU(.2),nn.Linear(16,48),nn.LeakyReLU(.2),nn.Linear(48,96))
    def forward(self,x):return self.net(x)

def normalize(x):
    s=v2.read(CACHE/'normalizer.json');return (np.asarray(x,dtype=np.float32)-np.asarray(s['mean'],np.float32))/np.asarray(s['std'],np.float32)

@torch.no_grad()
def evaluate(model,x):
    model.eval();total=0.
    for part in x.split(BATCH):total+=float((model(part)-part).square().sum())
    return dict(mse=total/x.numel())

def train(seed):
    p=prepare();d=directory(seed);d.mkdir(parents=True,exist_ok=True)
    if (d/'training_result.json').exists():assert v2.read(d/'training_result.json')['checkpoint_sha256']==sha(d/'last.pt');return
    if (d/'history.json').exists():raise RuntimeError('Preserve incomplete feature training before restart.')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');hw2.seed_everything(seed)
    model=FeatureAE().to(device);initial=base.controls.weights_sha(model.state_dict())
    x=torch.from_numpy(normalize(np.load(CACHE/'training_samples.npy',mmap_mode='r'))).reshape(-1,96).to(device)
    held=torch.from_numpy(normalize(np.load(CACHE/'validation_samples.npy',mmap_mode='r')[:200])).reshape(-1,96).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);generator=torch.Generator().manual_seed(seed);history=[];began=time.time()
    for epoch in range(1,EPOCHS+1):
        model.train();order=torch.randperm(len(x),generator=generator);order_hash=hashlib.sha256(order.numpy().tobytes()).hexdigest();online=0.;start=time.time()
        for ix in order.split(BATCH):
            batch=x[ix.to(device)];optimizer.zero_grad(set_to_none=True);loss=F.mse_loss(model(batch),batch);assert torch.isfinite(loss)
            loss.backward();optimizer.step();online+=float(loss.detach())*len(batch)
        fit=evaluate(model,x);val=evaluate(model,held)
        row=dict(epoch=epoch,training_objective=online/len(x),normal_eval_training=fit,normal_validation=val,
            eval_normal_mse_gap_ratio=(val['mse']-fit['mse'])/fit['mse'],sample_order_sha256=order_hash,seconds=time.time()-start)
        history.append(row);hw2.write_json(d/'history.json',history);print(json.dumps(dict(training_seed=seed,**row)),flush=True)
    torch.save(dict(state_dict=model.cpu().state_dict(),seed=seed,epoch=20,settings=SETTINGS,normalizer_sha256=sha(CACHE/'normalizer.json')),d/'last.pt')
    result=dict(seed=seed,selected_epoch=20,parameters=sum(q.numel() for q in model.parameters()),initial_weights_sha256=initial,
        checkpoint_sha256=sha(d/'last.pt'),history_sha256=sha(d/'history.json'),input_protocol_sha256=sha(OUT/'input_protocol.json'),
        source_sha256=sha(__file__),feature_cache_sha256=sha(OUT/'feature_cache.json'),clean_eval_training=fit,clean_eval_validation_normal=val,
        eval_normal_mse_gap_ratio=(val['mse']-fit['mse'])/fit['mse'],seconds=time.time()-began,official_test_loaded=False)
    hw2.write_json(d/'training_result.json',result);del model,x,held;torch.cuda.empty_cache()

def load_feature_ae(seed,device):
    state=torch.load(directory(seed)/'last.pt',map_location='cpu',weights_only=True);assert state['normalizer_sha256']==sha(CACHE/'normalizer.json')
    model=FeatureAE().to(device);model.load_state_dict(state['state_dict']);return model.eval()

@torch.no_grad()
def feature_map(encoder,model,x):
    stat=v2.read(CACHE/'normalizer.json');f=features(encoder,x).permute(0,2,3,1)
    mean=torch.tensor(stat['mean'],dtype=torch.float32,device=x.device);std=torch.tensor(stat['std'],dtype=torch.float32,device=x.device)
    z=(f-mean)/std;error=(model(z)-z).square().mean(-1)
    score=F.interpolate(error[:,None],size=(512,512),mode='bilinear',align_corners=False)[:,0].clamp_min(0).sqrt()
    score[:,:8]=0;score[:,-8:]=0;score[:,:,:8]=0;score[:,:,-8:]=0
    return score

def pixel_score(residual):return v2.score_map(residual,'squared',3,8)

def blend(pixel,feature,scale,weight):
    out=(1-weight)*pixel+weight*scale*feature;out[:8]=out[-8:]=0;out[:,:8]=out[:,-8:]=0;return out

@torch.no_grad()
def score_maps(seed):
    prepare();d=CACHE/f'seed{seed}';d.mkdir(exist_ok=True);meta=OUT/f'score_{seed}.json'
    if meta.exists():
        for n,h in v2.read(meta)['cache_sha256'].items():assert sha(d/n)==h,n
        return
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');encoder=load_encoder(device);model=load_feature_ae(seed,device)
    before=base.controls.weights_sha(encoder.state_dict())
    normal=np.load(base.NORMAL_SOURCE/'normal_images.npy',mmap_mode='r');validation=np.load(v2.CACHE/'images.npy',mmap_mode='r')
    for group,images in [('normal',normal),('validation',validation)]:
        arr=np.lib.format.open_memmap(d/f'{group}_scores.npy',mode='w+',dtype=np.float32,shape=images.shape)
        for start in range(0,len(images),4):arr[start:start+len(images[start:start+4])]=feature_map(encoder,model,torch.from_numpy(np.array(images[start:start+4,None])).to(device)).cpu().numpy()
        arr.flush()
    norm=np.load(d/'normal_scores.npy',mmap_mode='r');rs=np.load(base.NORMAL_SOURCE/'normal_residuals.npy',mmap_mode='r');qa=[];qb=[]
    for i in range(128):qa.extend(base.base_score([r[i] for r in rs])[8:-8:4,8:-8:4].ravel());qb.extend(norm[i,8:-8:4,8:-8:4].ravel())
    scale=float(np.quantile(qa,.999)/np.quantile(qb,.999));assert np.isfinite(scale) and scale>0
    assert before==base.controls.weights_sha(encoder.state_dict())
    hw2.write_json(meta,dict(normalizer=scale,normal_calibration_images=prepare()['normal_calibration_images'],frozen_encoder_state_sha256=before,
        checkpoint_sha256=sha(directory(seed)/'last.pt'),cache_sha256={n:sha(d/n) for n in ['normal_scores.npy','validation_scores.npy']},official_test_loaded=False))
    del model,encoder;torch.cuda.empty_cache()

def extract(seed):
    prepare();labels=v2.read(ORIGINAL/'validation_components.json');pix=np.load(v2.CACHE/'ensemble.npy',mmap_mode='r')
    a,b=[np.load(v2.CACHE/f'denoise_seed{s}.npy',mmap_mode='r') for s in SEEDS]
    fs=np.load(CACHE/f'seed{seed}/validation_scores.npy',mmap_mode='r');scale=v2.read(OUT/f'score_{seed}.json')['normalizer']
    for arm in ARMS:
        path=OUT/f"components_{seed}_{arm['index']}.json"
        if path.exists():continue
        entries=[]
        for i,old in enumerate(labels):
            found=components(blend(pixel_score(pix[i]),fs[i],scale,arm['weight']),(a[i]+b[i])/2)
            e=dict(image=old['image'],defective=old['defective'],components=found)
            if 'label_geometry' in old:
                e['label_geometry']=old['label_geometry']
                if found:e['diagnostic_nearest_component']=int(np.argmin([np.linalg.norm(np.asarray(c['center'])-e['label_geometry']['center']) for c in found]))
            entries.append(e)
        hw2.write_json(path,entries)
        if arm['index']==0:assert entries==labels,'Original pixel component drift'

def validate(seed,fs,inner=INNER):
    p=prepare();path=OUT/f'validation_{seed}_{fs}_{inner}.json'
    if path.exists():return
    entries=[v2.read(OUT/f'components_{seed}_{j}.json') for j in range(3)];original=entries[0]
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r');labels=np.array([e['defective'] for e in original]);cfg=p['geometry_config']
    report=dict(training_seed=seed,fold_seed=fs,inner_seed=inner,input_protocol_sha256=sha(OUT/'input_protocol.json'),folds=[],official_test_loaded=False)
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
        hw2.write_json(OUT/f'progress_{seed}_{fs}_{inner}.json',report);print(dict(seed=seed,partition=fs,fold=fold,selected_arm=selected,held_f1=rows[selected]['held_out']['f1']),flush=True)
    hw2.write_json(path,report)

def summaries(inner=INNER):
    rows=[]
    for seed in SEEDS:
        gap=v2.read(directory(seed)/'training_result.json')['eval_normal_mse_gap_ratio']
        for fs in FOLDS:
            r=v2.read(OUT/f'validation_{seed}_{fs}_{inner}.json');original=np.zeros((350,4),np.int64)
            for f in r['folds']:original[f['held_out_indices']]=f['original_counts']
            for arm in ['primary',0,1,2]:
                c=np.zeros_like(original);gaps=[];selected=[]
                for f in r['folds']:
                    j=f['selected_index'] if arm=='primary' else arm;x=f['candidates'][j];c[f['held_out_indices']]=x['held_out_counts'];gaps.append(x['fitting']['f1']-x['held_out']['f1']);selected.append(j)
                metric=hw2.confusion_metrics(*c.sum(0));of=hw2.confusion_metrics(*original.sum(0))['f1'];interval=paired(original,c)
                rows.append(dict(arm=str(arm),training_seed=seed,fold_seed=fs,inner_seed=inner,held_out=metric,matched_control_f1=of,original_f1=of,
                    difference_matched=metric['f1']-of,difference_original=metric['f1']-of,paired_matched_95=interval,paired_original_95=interval,
                    maximum_fit_minus_held=max(gaps),selected_indices=selected,normal_false_images=int(np.sum(c[:200,1]>0)),matched_normal_false_images=int(np.sum(original[:200,1]>0)),
                    original_normal_false_images=int(np.sum(original[:200,1]>0)),neural_normal_mse_gap_ratio=gap))
    return rows

gate=prior.gate
def run():
    prepare();build_features()
    for seed in SEEDS:train(seed);score_maps(seed)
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
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','run']);a=parser.parse_args();guard()
    with threadpool_limits(2):
        if a.command=='prepare':prepare()
        else:run()

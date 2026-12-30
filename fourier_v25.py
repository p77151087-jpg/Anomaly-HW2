"""Fixed focal-frequency AE loss with matched controls and nested Train validation.

Only the AE training objective changes. Official Test access is blocked.
"""
from __future__ import annotations
import argparse,hashlib,json,sys,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import ssim_v24 as base

hw2=base.hw2;v2=base.v2;controls=base.controls;multi=base.multi;v4=base.v4
ROOT=hw2.ROOT;OUT=hw2.RESULTS/'optimization_v25';CACHE=ROOT/'.cache/fourier_v25'
ORIGINAL=base.ORIGINAL;SEEDS=(42,123);FOLDS=(20261006,20261016)
INNER=2520;INNER_REPLICATION=22520;LOSS_WEIGHT=1.
FFL_SETTINGS=dict(alpha=1.,patch_factor=1,fft_norm='ortho',full_complex_fft=True,
    ave_spectrum=False,log_matrix=False,batch_matrix=False,weights_detached=True,
    normalization='Per image/channel max spectral magnitude; all-zero weights are zero without epsilon bias.',precision='FP32 FFT under AMP')
ARMS=[dict(index=0,loss='mse',name='matched_mse'),dict(index=1,loss='ffl',name='mse_plus_ffl')]
GATES=dict(base.GATES)
SOURCES=['fourier_v25.py','qa/preflight_fourier25.py','scripts/check_round25.py','scripts/run_round25.py']
DEPS=base.DEPS+['ssim_v24.py']
sha=base.sha;base_score=base.base_score;components=base.components
fit_models=base.fit_models;export_models=base.export_models;restore_models=base.restore_models
counts=base.counts;paired=base.paired

def directory(loss,seed):return controls.OUT/controls.name(0.,seed) if loss=='mse' else OUT/f'ffl_seed{seed}'
def cache_dir(loss,seed):return controls.CACHE/controls.name(0.,seed) if loss=='mse' else CACHE/f'ffl_seed{seed}'

def guard():
    forbidden=(ROOT/'data/Class8/Test').resolve()
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,Path)):
            try:p=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
            except (ValueError,OSError):return
            if p==forbidden or forbidden in p.parents:raise RuntimeError('Round25 forbids official Test access.')
    sys.addaudithook(audit)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True);path=OUT/'input_protocol.json'
    if path.exists():
        p=v2.read(path)
        for n,h in {**p['source_sha256'],**p['dependency_sha256'],**p['input_sha256']}.items():assert sha(ROOT/n)==h,n
        assert p['arms']==ARMS and p['ffl_settings']==FFL_SETTINGS and p['gates']==GATES
        return p
    splits=v2.read(hw2.RESULTS/'splits.json');train=splits['train_normal'];validation=splits['validation_normal']+splits['validation_defective']
    assert len(train)==800 and len(validation)==350 and all(not r['defective'] and not r['mask'] for r in train)
    assert {r['image'] for r in train}.isdisjoint(r['image'] for r in validation)
    frozen=v2.read(v4.OUT/'frozen_selection.json');prior=v2.read(controls.OUT/'verification.json');old=v2.read(base.OUT/'verification.json')
    assert prior['passed'] and old['passed'] and old['input_protocol_sha256']==sha(base.OUT/'input_protocol.json')
    for n,h in old['source_sha256'].items():assert sha(ROOT/n)==h,n
    for n,h in frozen['checkpoint_sha256'].items():assert sha(hw2.RESULTS/n)==h,n
    inputs=[hw2.RESULTS/'splits.json',base.OUT/'verification.json',base.OUT/'input_protocol.json',
        v4.OUT/'frozen_selection.json',controls.OUT/'verification.json',
        ORIGINAL/'validation_components.json',*[ORIGINAL/f'validation_{fs}.json' for fs in FOLDS],
        v2.CACHE/'images.npy',v2.CACHE/'truth.npy',v2.CACHE/'denoise_seed42.npy',v2.CACHE/'denoise_seed123.npy']
    inputs += [hw2.RESULTS/n for n in frozen['checkpoint_sha256']]
    inputs += [ROOT/r['image'] for r in train]
    for seed in SEEDS:
        d=directory('mse',seed);inputs += [d/'training_result.json',d/'history.json',d/'last.pt',d/'validation_components.json',cache_dir('mse',seed)/'signed.npy']
        inputs += [d/f'validation_{fs}.json' for fs in FOLDS]
    p=dict(source_sha256={n:sha(ROOT/n) for n in SOURCES},dependency_sha256={n:sha(ROOT/n) for n in DEPS},
        input_sha256={x.relative_to(ROOT).as_posix():sha(x) for x in inputs},config=asdict(controls.CONFIG),arms=ARMS,
        ffl_settings=FFL_SETTINGS,loss_weight=LOSS_WEIGHT,training_seeds=list(SEEDS),fold_seeds=list(FOLDS),inner_seed=INNER,replication_inner_seed=INNER_REPLICATION,
        gates=GATES,geometry_config=frozen['config'],original_checkpoint_sha256=frozen['checkpoint_sha256'],
        training_images=[r['image'] for r in train],validation_images=[r['image'] for r in validation],
        loss='MSE + 1.0 * Focal Frequency Loss; full orthonormal FFT, detached per-image/channel normalized magnitude weights, alpha1.',
        training='Same Compact AE p0 and retained Round12 MSE controls:800 normal images,initialization,minibatch order,Adam .001,batch4,AMP,20fixed epochs. Raw training PNGs additionally hashed before this run.',
        scoring='Unchanged RMS3 residual score of compact AE and two fixed denoising reconstructions. Threshold .06,border8,closing3,area12,elongation1.5 and geometry config are frozen; no new frequency anomaly score.',
        checkpoint='Final epoch20 fixed before training; no early stopping or F1 checkpoint search.',
        nested='Per initialization, two outerfivefold280/70 partitions; inner210/70 seed2520+fold selects MSE or MSE+FFL; refit geometry on280,scoreouter70. Fixed arms diagnostics only. Tie selects MSE.',
        replication='Only if all4primarycomparisons pass preregistered gates, repeat inner22520 before proposing adoption. No official Test.',
        empty_training_policy='Retain Round24 fitting-only class prior and zero-matched-geometry policy. No held-out labels enter inference.',
        technical_reference='https://arxiv.org/abs/2012.12821',official_source='https://github.com/EndlessSora/focal-frequency-loss/blob/master/focal_frequency_loss/focal_frequency_loss.py',
        adaptation='FFL default formula added at fixed coefficient1 to our existing Compact AE MSE. Not a reproduction of paper model/training budget; coefficient is not a demonstrated DAGM optimum.',
        official_test_loaded=False,official_test_evaluation_rounds=5,
        limitations='Same350 Train validation pool reused during extensive development; two partitions overlap and bootstrap omits adaptive selection and fold dependence. Geometry uses fitting-only Train weak elliptical labels; system is not wholly unsupervised. New experiments are not a fresh independent benchmark.')
    hw2.write_json(path,p);return p

def focal_frequency(pred,target):
    """Official default FFL formula with detached weights and unbiased zero handling."""
    with torch.autocast(device_type=pred.device.type,enabled=False):
        error=torch.fft.fft2(pred.float(),norm='ortho')-torch.fft.fft2(target.float(),norm='ortho')
        distance=error.real.square()+error.imag.square()
        magnitude=distance.detach().sqrt()
        maximum=magnitude.amax(dim=(-2,-1),keepdim=True)
        denominator=torch.where(maximum>0,maximum,torch.ones_like(maximum))
        weight=(magnitude/denominator).clamp(0,1).detach()
        return (weight*distance).mean()

def train(seed):
    p=prepare();d=directory('ffl',seed);d.mkdir(parents=True,exist_ok=True)
    if (d/'training_result.json').exists():
        r=v2.read(d/'training_result.json');assert r['checkpoint_sha256']==sha(d/'last.pt');return
    if (d/'history.json').exists():raise RuntimeError('Preserve incomplete training before restarting.')
    splits=v2.read(hw2.RESULTS/'splits.json');training,_=hw2.load_arrays(splits['train_normal'],512,masks=False)
    normal=np.load(v2.CACHE/'images.npy',mmap_mode='r')[:200,None]
    hw2.seed_everything(seed);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=controls.DropoutAutoencoder(0.).to(device);initial=controls.weights_sha(model.state_dict())
    reference=v2.read(directory('mse',seed)/'training_result.json');assert initial==reference['initial_weights_sha256']
    old_history=v2.read(directory('mse',seed)/'history.json');optimizer=torch.optim.Adam(model.parameters(),lr=controls.CONFIG.learning_rate)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda');order=torch.Generator().manual_seed(seed);history=[];started=time.time()
    for epoch in range(1,21):
        began=time.time();model.train();ix=torch.randperm(800,generator=order).numpy();order_sha=hashlib.sha256(ix.tobytes()).hexdigest()
        assert order_sha==old_history[epoch-1]['minibatch_order_sha256'];total=np.zeros(3)
        for k,start in enumerate(range(0,800,4)):
            x=torch.from_numpy(training[ix[start:start+4]]).to(device);optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                pred=controls.isolated_forward(model,x,3300000+seed*100000+epoch*1000+k)
                mse=F.mse_loss(pred,x);freq=focal_frequency(pred,x);loss=mse+LOSS_WEIGHT*freq
            assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.step(optimizer);scaler.update()
            total+=np.array([float(loss.detach()),float(mse.detach()),float(freq.detach())])*len(x)
        fit=hw2.reconstruction_metrics(model,training[:200],device);held=hw2.reconstruction_metrics(model,normal,device)
        row=dict(epoch=epoch,training_objective=total[0]/800,training_mse_term=total[1]/800,training_ffl_term=total[2]/800,
            normal_eval_train_probe=fit,normal_validation=held,eval_normal_mse_gap_ratio=(held['mse']-fit['mse'])/fit['mse'],
            minibatch_order_sha256=order_sha,seconds=time.time()-began)
        history.append(row);hw2.write_json(d/'history.json',history);print(json.dumps(dict(training_seed=seed,**row)),flush=True)
    torch.save(dict(state_dict=model.cpu().state_dict(),seed=seed,epoch=20,initial_weights_sha256=initial,config=p['config'],loss_weight=LOSS_WEIGHT,ffl_settings=FFL_SETTINGS),d/'last.pt');model.to(device)
    fit=hw2.reconstruction_metrics(model,training,device);held=hw2.reconstruction_metrics(model,normal,device)
    r=dict(seed=seed,selected_epoch=20,initial_weights_sha256=initial,checkpoint_sha256=sha(d/'last.pt'),history_sha256=sha(d/'history.json'),
        input_protocol_sha256=sha(OUT/'input_protocol.json'),source_sha256=sha(__file__),training_images=p['training_images'],
        clean_eval_training=fit,clean_eval_validation_normal=held,eval_normal_mse_gap_ratio=(held['mse']-fit['mse'])/fit['mse'],
        parameters=sum(x.numel() for x in model.parameters()),seconds=time.time()-started,official_test_loaded=False)
    hw2.write_json(d/'training_result.json',r);del model;torch.cuda.empty_cache()

@torch.inference_mode()
def signed(seed):
    d=directory('ffl',seed);target=cache_dir('ffl',seed);target.mkdir(parents=True,exist_ok=True)
    if (d/'residual_cache.json').exists():assert v2.read(d/'residual_cache.json')['signed_sha256']==sha(target/'signed.npy');return
    state=torch.load(d/'last.pt',map_location='cpu',weights_only=True);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=controls.DropoutAutoencoder(0.).to(device);model.load_state_dict(state['state_dict']);model.eval()
    images=np.load(v2.CACHE/'images.npy',mmap_mode='r');arr=np.lib.format.open_memmap(target/'signed.npy',mode='w+',dtype=np.float32,shape=images.shape)
    for start in range(0,350,4):
        x=torch.from_numpy(np.array(images[start:start+4,None])).to(device);arr[start:start+len(x)]=(model(x)-x)[:,0].cpu().numpy()
    arr.flush();hw2.write_json(d/'residual_cache.json',dict(signed_sha256=sha(target/'signed.npy'),checkpoint_sha256=sha(d/'last.pt'),official_test_loaded=False))
    del model;torch.cuda.empty_cache()

def extract(seed):
    prepare();labels=v2.read(ORIGINAL/'validation_components.json');a,b=[np.load(v2.CACHE/f'denoise_seed{s}.npy',mmap_mode='r') for s in SEEDS]
    for arm in ARMS:
        path=OUT/f"components_{seed}_{arm['index']}.json"
        if path.exists():continue
        r=np.load(cache_dir(arm['loss'],seed)/'signed.npy',mmap_mode='r');entries=[]
        for i,old in enumerate(labels):
            found=components(base_score([r[i],a[i],b[i]]),(a[i]+b[i])/2.)
            entry=dict(image=old['image'],defective=old['defective'],components=found)
            if 'label_geometry' in old:
                entry['label_geometry']=old['label_geometry']
                if found:entry['diagnostic_nearest_component']=int(np.argmin([np.linalg.norm(np.asarray(c['center'])-old['label_geometry']['center']) for c in found]))
            entries.append(entry)
        hw2.write_json(path,entries)
        if arm['index']==0:assert entries==v2.read(directory('mse',seed)/'validation_components.json'),'Matched control extraction drift'

def validate(seed,fs,inner=INNER):
    p=prepare();path=OUT/f'validation_{seed}_{fs}_{inner}.json'
    if path.exists():return
    entries=[v2.read(OUT/f'components_{seed}_{j}.json') for j in range(2)];original=v2.read(ORIGINAL/'validation_components.json')
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r');labels=np.array([e['defective'] for e in original]);cfg=p['geometry_config']
    report=dict(training_seed=seed,fold_seed=fs,inner_seed=inner,input_protocol_sha256=sha(OUT/'input_protocol.json'),folds=[],official_test_loaded=False)
    for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=fs).split(original,labels)):
        a,b=train_test_split(fit,test_size=.25,stratify=labels[fit],random_state=inner+fold);history=[];rows=[]
        for j in range(2):
            model=fit_models(entries[j],a,cfg);c=counts(entries[j],truth,b,model,cfg)
            history.append(dict(candidate_index=j,inner_counts=c.tolist(),inner_f1=hw2.confusion_metrics(*c.sum(0))['f1'],models=export_models(model)))
        selected=max(history,key=lambda x:x['inner_f1'])['candidate_index']
        for j in range(2):
            model=fit_models(entries[j],fit,cfg);hc=counts(entries[j],truth,held,model,cfg);fc=counts(entries[j],truth,fit,model,cfg)
            rows.append(dict(candidate_index=j,held_out_counts=hc.tolist(),fitting_counts=fc.tolist(),held_out=hw2.confusion_metrics(*hc.sum(0)),fitting=hw2.confusion_metrics(*fc.sum(0)),models=export_models(model)))
        old=fit_models(original,fit,cfg);oc=counts(original,truth,held,old,cfg)
        report['folds'].append(dict(fold=fold,fitting_indices=fit.tolist(),held_out_indices=held.tolist(),inner_fitting_indices=a.tolist(),inner_validation_indices=b.tolist(),inner_history=history,selected_index=selected,candidates=rows,original_counts=oc.tolist(),original_models=export_models(old)))
        hw2.write_json(OUT/f'progress_{seed}_{fs}_{inner}.json',report)
        print(dict(training_seed=seed,fold_seed=fs,fold=fold,selected_arm=selected,held_f1=rows[selected]['held_out']['f1']),flush=True)
    hw2.write_json(path,report)

def summaries(inner=INNER):
    rows=[]
    for seed in SEEDS:
        gap=v2.read(directory('ffl',seed)/'training_result.json')['eval_normal_mse_gap_ratio']
        for fs in FOLDS:
            r=v2.read(OUT/f'validation_{seed}_{fs}_{inner}.json');matched=np.zeros((350,4),np.int64);original=np.zeros_like(matched)
            for f in r['folds']:matched[f['held_out_indices']]=f['candidates'][0]['held_out_counts'];original[f['held_out_indices']]=f['original_counts']
            for arm in ['primary',0,1]:
                c=np.zeros_like(matched);gaps=[];selected=[]
                for f in r['folds']:
                    j=f['selected_index'] if arm=='primary' else arm;x=f['candidates'][j];c[f['held_out_indices']]=x['held_out_counts'];gaps.append(x['fitting']['f1']-x['held_out']['f1']);selected.append(j)
                metric=hw2.confusion_metrics(*c.sum(0));mf=hw2.confusion_metrics(*matched.sum(0))['f1'];of=hw2.confusion_metrics(*original.sum(0))['f1']
                rows.append(dict(arm=str(arm),training_seed=seed,fold_seed=fs,inner_seed=inner,held_out=metric,matched_control_f1=mf,original_f1=of,
                    difference_matched=metric['f1']-mf,difference_original=metric['f1']-of,paired_matched_95=paired(matched,c),paired_original_95=paired(original,c),
                    maximum_fit_minus_held=max(gaps),selected_indices=selected,normal_false_images=int(np.sum(c[:200,1]>0)),
                    matched_normal_false_images=int(np.sum(matched[:200,1]>0)),original_normal_false_images=int(np.sum(original[:200,1]>0)),neural_normal_mse_gap_ratio=gap))
    return rows

def gate(rows):
    primary=[x for x in rows if x['arm']=='primary'];assert len(primary)==4
    return all(x['difference_matched']>.003 and x['difference_original']>.003 and x['paired_matched_95'][0]>0 and x['paired_original_95'][0]>0 and x['maximum_fit_minus_held']<.10 and x['neural_normal_mse_gap_ratio']<.10 and x['normal_false_images']<=min(x['matched_normal_false_images'],x['original_normal_false_images']) for x in primary)

def run():
    prepare()
    for seed in SEEDS:train(seed);signed(seed)
    for seed in SEEDS:
        extract(seed)
        for fs in FOLDS:validate(seed,fs)
    rows=summaries();passed=gate(rows);hw2.write_json(OUT/'summary.json',dict(rows=rows,first_gate_passed=passed,official_test_loaded=False))
    if passed:
        for seed in SEEDS:
            for fs in FOLDS:validate(seed,fs,INNER_REPLICATION)
        extra=summaries(INNER_REPLICATION);hw2.write_json(OUT/'replication_summary.json',dict(rows=extra,gate_passed=gate(extra),official_test_loaded=False))
    print(dict(first_gate_passed=passed),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','run']);a=parser.parse_args();guard()
    with threadpool_limits(2):
        if a.command=='prepare':prepare()
        else:run()

"""Normal-only AE with fixed multiscale signed Sobel reconstruction loss.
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

hw2=base.hw2;v2=base.v2;controls=base.controls;multi=base.multi
ROOT=hw2.ROOT;OUT=hw2.RESULTS/'optimization_v32';CACHE=ROOT/'.cache/gradient_v32'
SEEDS=(42,123);FOLDS=(20261006,20261016);INNER=3220;INNER_REPLICATION=23220;EPOCHS=20;BATCH=4
ORIGINAL=base.ORIGINAL
RETAINED=hw2.RESULTS/'optimization_v30';RETAINED_CACHE=ROOT/'.cache/contractive_v30'
ARMS=[dict(index=0,name='fp32_mse',reference_fraction=0.),dict(index=1,name='gradient_weak',reference_fraction=.05),dict(index=2,name='gradient_strong',reference_fraction=.2)]
SOURCES=['gradient_v32.py','qa/preflight_gradient32.py','scripts/check_round32.py','scripts/run_round32.py']
DEPS=base.DEPS+['ssim_v24.py','fourier_v25.py','scripts/check_round25.py','qa/preflight_fourier25.py','contractive_v30.py']
SETTINGS=dict(architecture='Retained Compact AE p0,518129parameters,no dropout/BatchNorm or skips',
    training='800normal Train images,512x512,Adam.001,batch4,FP32 without TF32,20fixedepochs; matched initialization and minibatch order. Two retained Round30 FP32MSE controls,4new trainings.',
    objective='MSE + lambda * average over scales1,2,4 of mean((Sobel_x(avgpool_s(prediction-input)))^2+(Sobel_y(avgpool_s(prediction-input)))^2)/2. Sobel kernels normalized /8; reflect padding1 after nonoverlapping average pooling.',
    coefficient='lambda=fraction*(reference_MSE/reference_gradient_loss); fractions0,.05,.2,normal-only reference retained Round30 seed42 FP32MSE checkpoint,first32 fitting normals. Same fixed coefficients across seeds.',
    scoring='Unchanged signed AE residual replaces compact member of original3AE RMS3 agreement. No new scale or scoreblend; threshold.06,border8,closing3,area12,elongation1.5 and geometry policy fixed.',
    diagnostics='Epoch first32 train/held clean MSE. Final all800/200 clean MSE and mean multiscale Sobel loss. No validation-loss or F1 checkpoint selection.',
    interpretation='Signed Sobel gradient matching at3scales,not original absolute-gradient GDL or a published DAGM result. Better normal edges can still reduce defect contrast; F1 must be measured.')
GATES=dict(base.GATES,maximum_normal_gradient_gap_ratio=.10)
sha=base.sha;components=base.components;fit_models=base.fit_models;counts=base.counts
export_models=base.export_models;restore_models=base.restore_models;paired=base.paired;base_score=base.base_score


def guard():
    forbidden=(ROOT/'data/Class8/Test').resolve()
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,Path)):
            try:p=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
            except (ValueError,OSError):return
            if p==forbidden or forbidden in p.parents:raise RuntimeError('Round32 forbids official Test access.')
    sys.addaudithook(audit)


def precision():
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def directory(arm,seed):return (RETAINED if arm==0 else OUT)/f"{ARMS[arm]['name']}_seed{seed}"
def cache_dir(arm,seed):return (RETAINED_CACHE if arm==0 else CACHE)/directory(arm,seed).name


def gradient_loss(prediction,target):
    error=prediction-target;terms=[]
    kernel=error.new_tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])/8
    kernels=torch.stack([kernel,kernel.T])[:,None]
    for scale in (1,2,4):
        e=error if scale==1 else F.avg_pool2d(error,scale,scale)
        grad=F.conv2d(F.pad(e,(1,1,1,1),mode='reflect'),kernels)
        terms.append(grad.square().mean())
    return torch.stack(terms).mean()


@torch.inference_mode()
def reference_diagnostics(model,images):
    model.eval();device=next(model.parameters()).device;values=[]
    for start in range(0,len(images),BATCH):
        x=torch.from_numpy(np.array(images[start:start+BATCH])).to(device);pred=model(x)
        values.append([float((pred-x).square().mean()),float(gradient_loss(pred,x))])
    return dict(mse=float(np.mean(values,axis=0)[0]),gradient_loss=float(np.mean(values,axis=0)[1]),images=len(images))


def calibration():
    path=OUT/'calibration.json'
    if path.exists():return v2.read(path)
    precision();records=v2.read(hw2.RESULTS/'splits.json')['train_normal'][:32]
    assert all(not x['defective'] and not x['mask'] for x in records)
    training,_=hw2.load_arrays(records,512,masks=False);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    old=directory(0,42)/'last.pt';model=controls.DropoutAutoencoder(0.).to(device)
    model.load_state_dict(torch.load(old,map_location='cpu',weights_only=True)['state_dict'])
    result=reference_diagnostics(model,training);assert result['mse']>0 and result['gradient_loss']>0
    scale=result['mse']/result['gradient_loss']
    r=dict(reference=result,coefficient_scale=scale,lambdas=[a['reference_fraction']*scale for a in ARMS],
        images=[r['image'] for r in records],checkpoint_sha256=sha(old),source_sha256=sha(__file__),official_test_loaded=False)
    hw2.write_json(path,r);del model;torch.cuda.empty_cache();return r


def prepare():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True);path=OUT/'input_protocol.json'
    if path.exists():
        p=v2.read(path)
        for n,h in {**p['source_sha256'],**p['dependency_sha256'],**p['input_sha256']}.items():assert sha(ROOT/n)==h,n
        assert p['settings']==SETTINGS and p['arms']==ARMS and p['gates']==GATES
        return p
    splits=v2.read(hw2.RESULTS/'splits.json');training=splits['train_normal'];val=splits['validation_normal']+splits['validation_defective']
    assert len(training)==800 and len(val)==350 and all(not r['defective'] and not r['mask'] for r in training)
    assert {r['image'] for r in training}.isdisjoint(r['image'] for r in val)
    prior=v2.read(hw2.RESULTS/'optimization_v31/verification.json');assert prior['passed'] and prior['input_protocol_sha256']==sha(hw2.RESULTS/'optimization_v31/input_protocol.json')
    frozen=v2.read(base.v4.OUT/'frozen_selection.json')
    for n,h in frozen['checkpoint_sha256'].items():assert sha(hw2.RESULTS/n)==h,n
    inputs=[hw2.RESULTS/'splits.json',base.v4.OUT/'frozen_selection.json',hw2.RESULTS/'optimization_v31/verification.json',hw2.RESULTS/'optimization_v31/input_protocol.json',
        ORIGINAL/'validation_components.json',*[ORIGINAL/f'validation_{fs}.json' for fs in FOLDS],
        *[v2.CACHE/n for n in ['images.npy','truth.npy','denoise_seed42.npy','denoise_seed123.npy']]]
    inputs += [hw2.RESULTS/n for n in frozen['checkpoint_sha256']]+[ROOT/record['image'] for record in training]
    retained=v2.read(RETAINED/'verification.json');assert retained['passed']
    inputs += [RETAINED/'verification.json',RETAINED/'input_protocol.json']
    for seed in SEEDS:
        d=directory(0,seed);result=v2.read(d/'training_result.json');assert result['checkpoint_sha256']==sha(d/'last.pt')
        inputs += [d/'last.pt',d/'training_result.json',d/'history.json',d/'residual_cache.json',cache_dir(0,seed)/'signed.npy']
    c=calibration();inputs.append(OUT/'calibration.json')
    p=dict(source_sha256={n:sha(ROOT/n) for n in SOURCES},dependency_sha256={n:sha(ROOT/n) for n in DEPS},input_sha256={x.relative_to(ROOT).as_posix():sha(x) for x in inputs},
        config=asdict(controls.CONFIG),settings=SETTINGS,arms=ARMS,lambdas=c['lambdas'],gates=GATES,training_seeds=list(SEEDS),fold_seeds=list(FOLDS),inner_seed=INNER,replication_inner_seed=INNER_REPLICATION,
        geometry_config=frozen['config'],original_checkpoint_sha256=frozen['checkpoint_sha256'],training_images=[r['image'] for r in training],validation_images=[r['image'] for r in val],
        checkpoint='Fixed final epoch20; no early stopping, validation-loss or F1 checkpoint selection.',
        nested='Two seeds x two outer5fold280/70 partitions. Inner210/70 selects retained FP32MSE/weak-gradient/strong-gradient,then geometry refits280 and scores70. Original frozen model only a separate control. Fixed arms diagnostic.',
        replication='Only all4primary pass => repeat inner23220 before adoption. No Test in this round.',
        adaptation='Three-scale signed Sobel gradient reconstruction adapted from general gradient-loss motivation,not the original absolute-gradient GDL formula; normal-only full-resolution AE.',
        technical_reference='https://arxiv.org/abs/1511.05440',official_test_loaded=False,official_test_evaluation_rounds=5,neural_training=True,new_neural_models=4,retained_controls=2,
        limitations='Same350 Train validation images reused extensively; partitions overlap; bootstrap excludes adaptive tuning history and fold dependence. Geometry uses weak fitting labels,whole pipeline supervised. Small clean normal MSE or gradient gaps cannot establish no overfitting. New loss may also reconstruct defects better and reduce contrast.')
    hw2.write_json(path,p);print(dict(frozen_lambdas=c['lambdas']),flush=True);return p


def train(arm,seed,training,normal):
    p=prepare();d=directory(arm,seed);d.mkdir(parents=True,exist_ok=True)
    if (d/'training_result.json').exists():assert v2.read(d/'training_result.json')['checkpoint_sha256']==sha(d/'last.pt');return
    assert not (d/'history.json').exists(),'Preserve interrupted training before restarting.'
    precision();hw2.seed_everything(seed);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=controls.DropoutAutoencoder(0.).to(device);initial=controls.weights_sha(model.state_dict())
    olddir=directory(0,seed);assert initial==v2.read(olddir/'training_result.json')['initial_weights_sha256']
    old=v2.read(olddir/'history.json');optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    order=torch.Generator().manual_seed(seed);history=[];began=time.time();weight=p['lambdas'][arm]
    for epoch in range(1,EPOCHS+1):
        start_epoch=time.time();model.train();indices=torch.randperm(800,generator=order).numpy();oh=hashlib.sha256(indices.tobytes()).hexdigest()
        assert oh==old[epoch-1]['minibatch_order_sha256'];total=np.zeros(3)
        for k,start in enumerate(range(0,800,BATCH)):
            x=torch.from_numpy(training[indices[start:start+BATCH]]).to(device);optimizer.zero_grad(set_to_none=True)
            prediction=model(x);mse=F.mse_loss(prediction,x);penalty=gradient_loss(prediction,x)
            loss=mse+weight*penalty
            assert torch.isfinite(loss);loss.backward();optimizer.step();total+=np.array([float(loss.detach()),float(mse.detach()),float(penalty.detach())])*len(x)
        fit=hw2.reconstruction_metrics(model,training[:32],device);held=hw2.reconstruction_metrics(model,normal[:32],device)
        row=dict(epoch=epoch,training_objective=total[0]/800,training_mse_term=total[1]/800,training_gradient_term=total[2]/800,
            normal_training_probe=fit,normal_held_probe=held,normal_probe_mse_gap_ratio=held['mse']/fit['mse']-1,
            minibatch_order_sha256=oh,seconds=time.time()-start_epoch)
        history.append(row);hw2.write_json(d/'history.json',history);print(json.dumps(dict(arm=arm,training_seed=seed,**row)),flush=True)
    torch.save(dict(state_dict=model.cpu().state_dict(),seed=seed,arm=arm,epoch=20,lambda_value=weight,settings=SETTINGS,initial_weights_sha256=initial),d/'last.pt');model.to(device)
    fit=hw2.reconstruction_metrics(model,training,device);held=hw2.reconstruction_metrics(model,normal,device);diagnostic=reference_diagnostics(model,training)
    r=dict(seed=seed,arm=arm,selected_epoch=20,lambda_value=weight,parameters=sum(q.numel() for q in model.parameters()),initial_weights_sha256=initial,
        checkpoint_sha256=sha(d/'last.pt'),history_sha256=sha(d/'history.json'),input_protocol_sha256=sha(OUT/'input_protocol.json'),source_sha256=sha(__file__),
        clean_eval_training=fit,clean_eval_validation_normal=held,eval_normal_mse_gap_ratio=held['mse']/fit['mse']-1,diagnostics=diagnostic,held_gradient_diagnostics=reference_diagnostics(model,normal),seconds=time.time()-began,official_test_loaded=False)
    hw2.write_json(d/'training_result.json',r);print(dict(finished=d.name,normal_gap=r['eval_normal_mse_gap_ratio'],diagnostics=diagnostic),flush=True);del model;torch.cuda.empty_cache()


def control_diagnostics(seed,training,normal):
    path=OUT/f'control_diagnostics_{seed}.json'
    if path.exists():
        saved=v2.read(path);assert saved['checkpoint_sha256']==sha(directory(0,seed)/'last.pt');return saved
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=controls.DropoutAutoencoder(0.).to(device)
    model.load_state_dict(torch.load(directory(0,seed)/'last.pt',map_location='cpu',weights_only=True)['state_dict'])
    result=dict(training=reference_diagnostics(model,training),held=reference_diagnostics(model,normal),checkpoint_sha256=sha(directory(0,seed)/'last.pt'),input_protocol_sha256=sha(OUT/'input_protocol.json'),official_test_loaded=False)
    hw2.write_json(path,result);del model;torch.cuda.empty_cache();return result


@torch.inference_mode()
def signed(arm,seed):
    d=directory(arm,seed);target=cache_dir(arm,seed);target.mkdir(parents=True,exist_ok=True);meta=d/'residual_cache.json'
    if meta.exists():assert v2.read(meta)['signed_sha256']==sha(target/'signed.npy');return
    precision();device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=controls.DropoutAutoencoder(0.).to(device)
    model.load_state_dict(torch.load(d/'last.pt',map_location='cpu',weights_only=True)['state_dict']);model.eval()
    images=np.load(v2.CACHE/'images.npy',mmap_mode='r');dst=np.lib.format.open_memmap(target/'signed.npy',mode='w+',dtype=np.float32,shape=images.shape)
    for start in range(0,350,BATCH):
        x=torch.from_numpy(np.array(images[start:start+BATCH,None])).to(device);dst[start:start+len(x)]=(model(x)-x)[:,0].cpu().numpy()
    dst.flush();hw2.write_json(meta,dict(signed_sha256=sha(target/'signed.npy'),checkpoint_sha256=sha(d/'last.pt'),official_test_loaded=False));del model;torch.cuda.empty_cache()


def extract(seed):
    prepare();original=v2.read(ORIGINAL/'validation_components.json');a,b=[np.load(v2.CACHE/f'denoise_seed{s}.npy',mmap_mode='r') for s in SEEDS]
    for arm in range(3):
        path=OUT/f'components_{seed}_{arm}.json'
        if path.exists():continue
        residual=np.load(cache_dir(arm,seed)/'signed.npy',mmap_mode='r');entries=[]
        for i,e in enumerate(original):
            found=components(base_score([residual[i],a[i],b[i]]),(a[i]+b[i])/2)
            row=dict(image=e['image'],defective=e['defective'],components=found)
            if 'label_geometry' in e:
                row['label_geometry']=e['label_geometry']
                if found:row['diagnostic_nearest_component']=int(np.argmin([np.linalg.norm(np.asarray(c['center'])-e['label_geometry']['center']) for c in found]))
            entries.append(row)
        hw2.write_json(path,entries)


def validate(seed,fs,inner=INNER):
    p=prepare();path=OUT/f'validation_{seed}_{fs}_{inner}.json'
    if path.exists():return
    entries=[v2.read(OUT/f'components_{seed}_{j}.json') for j in range(3)];original=v2.read(ORIGINAL/'validation_components.json')
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r');labels=np.array([e['defective'] for e in original]);cfg=p['geometry_config']
    report=dict(training_seed=seed,fold_seed=fs,inner_seed=inner,input_protocol_sha256=sha(OUT/'input_protocol.json'),folds=[],official_test_loaded=False)
    for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=fs).split(original,labels)):
        a,b=train_test_split(fit,test_size=.25,stratify=labels[fit],random_state=inner+fold);history=[];candidates=[]
        for j in range(3):
            models=fit_models(entries[j],a,cfg);c=counts(entries[j],truth,b,models,cfg)
            history.append(dict(candidate_index=j,inner_counts=c.tolist(),inner_f1=hw2.confusion_metrics(*c.sum(0))['f1'],models=export_models(models)))
        selected=max(history,key=lambda x:x['inner_f1'])['candidate_index']
        for j in range(3):
            models=fit_models(entries[j],fit,cfg);hc=counts(entries[j],truth,held,models,cfg);fc=counts(entries[j],truth,fit,models,cfg)
            candidates.append(dict(candidate_index=j,held_out_counts=hc.tolist(),fitting_counts=fc.tolist(),held_out=hw2.confusion_metrics(*hc.sum(0)),fitting=hw2.confusion_metrics(*fc.sum(0)),models=export_models(models)))
        old=fit_models(original,fit,cfg);oc=counts(original,truth,held,old,cfg)
        report['folds'].append(dict(fold=fold,fitting_indices=fit.tolist(),held_out_indices=held.tolist(),inner_fitting_indices=a.tolist(),inner_validation_indices=b.tolist(),inner_history=history,selected_index=selected,candidates=candidates,original_counts=oc.tolist(),original_models=export_models(old)))
        hw2.write_json(OUT/f'progress_{seed}_{fs}_{inner}.json',report);print(dict(seed=seed,partition=fs,fold=fold,selected_arm=selected,held_f1=candidates[selected]['held_out']['f1']),flush=True)
    hw2.write_json(path,report)


def summaries(inner=INNER):
    rows=[]
    for seed in SEEDS:
        results=[v2.read(directory(j,seed)/'training_result.json') for j in range(3)]
        diagnostics=[v2.read(OUT/f'control_diagnostics_{seed}.json')]+[dict(training=results[j]['diagnostics'],held=results[j]['held_gradient_diagnostics']) for j in [1,2]]
        for fs in FOLDS:
            report=v2.read(OUT/f'validation_{seed}_{fs}_{inner}.json');matched=np.zeros((350,4),np.int64);original=np.zeros_like(matched)
            for f in report['folds']:matched[f['held_out_indices']]=f['candidates'][0]['held_out_counts'];original[f['held_out_indices']]=f['original_counts']
            for arm in ['primary',0,1,2]:
                c=np.zeros_like(matched);gaps=[];selected=[]
                for f in report['folds']:
                    j=f['selected_index'] if arm=='primary' else arm;q=f['candidates'][j];c[f['held_out_indices']]=q['held_out_counts'];gaps.append(q['fitting']['f1']-q['held_out']['f1']);selected.append(j)
                m=hw2.confusion_metrics(*c.sum(0));mf=hw2.confusion_metrics(*matched.sum(0))['f1'];of=hw2.confusion_metrics(*original.sum(0))['f1']
                rows.append(dict(arm=str(arm),training_seed=seed,fold_seed=fs,inner_seed=inner,held_out=m,matched_control_f1=mf,original_f1=of,
                    difference_matched=m['f1']-mf,difference_original=m['f1']-of,paired_matched_95=paired(matched,c),paired_original_95=paired(original,c),maximum_fit_minus_held=max(gaps),selected_indices=selected,
                    normal_false_images=int(np.sum(c[:200,1]>0)),matched_normal_false_images=int(np.sum(matched[:200,1]>0)),original_normal_false_images=int(np.sum(original[:200,1]>0)),
                    neural_normal_mse_gap_ratio=max(results[j]['eval_normal_mse_gap_ratio'] for j in selected),
                    neural_normal_gradient_gap_ratio=max(diagnostics[j]['held']['gradient_loss']/diagnostics[j]['training']['gradient_loss']-1 for j in selected)))
    return rows


def gate(rows):
    primary=[r for r in rows if r['arm']=='primary'];assert len(primary)==4
    return all(r['difference_matched']>.003 and r['difference_original']>.003 and r['paired_matched_95'][0]>0 and r['paired_original_95'][0]>0 and r['maximum_fit_minus_held']<.10 and r['neural_normal_mse_gap_ratio']<.10
        and r['normal_false_images']<=min(r['matched_normal_false_images'],r['original_normal_false_images']) and r['neural_normal_gradient_gap_ratio']<.10 for r in primary)


def run():
    precision();prepare();splits=v2.read(hw2.RESULTS/'splits.json');training,_=hw2.load_arrays(splits['train_normal'],512,masks=False);normal=np.load(v2.CACHE/'images.npy',mmap_mode='r')[:200,None]
    for seed in SEEDS:
        control_diagnostics(seed,training,normal)
        for arm in range(3):train(arm,seed,training,normal);signed(arm,seed)
    del training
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
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('command',choices=['prepare','run']);args=a.parse_args();guard()
    with threadpool_limits(2):
        if args.command=='prepare':prepare()
        else:run()

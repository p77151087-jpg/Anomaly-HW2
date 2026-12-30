"""Normal-only small spatial VAE with matched AE and nested Train F1.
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
ROOT=hw2.ROOT;OUT=hw2.RESULTS/'optimization_v31';CACHE=ROOT/'.cache/vae_v31'
SEEDS=(42,123);FOLDS=(20261006,20261016);INNER=3120;INNER_REPLICATION=23120;EPOCHS=20;BATCH=4
ORIGINAL=base.ORIGINAL
ARMS=[dict(index=0,name='spatial_ae',beta=0.),dict(index=1,name='vae_weak',beta=.0001),dict(index=2,name='vae_strong',beta=.001)]
SOURCES=['vae_v31.py','qa/preflight_vae31.py','scripts/check_round31.py','scripts/run_round31.py']
DEPS=base.DEPS+['ssim_v24.py','fourier_v25.py','scripts/check_round25.py','qa/preflight_fourier25.py']
SETTINGS=dict(architecture='Compact encoder128x32x32,Conv1x1 mean/logvar heads16x32x32,Conv1x1 lift128,retained decoder; no dropout,BN or skips. Same instantiated heads in AE control; its unused variance head receives no gradients.',
    training='800normal Train images,512x512,Adam.001,batch4,FP32 without TF32,20fixedepochs; matched initialization and minibatch order across all3arms',
    objective='MSE + beta*min(epoch/5,1)*mean_latent[.5*(mu^2+exp(logvar)-1-logvar)]; logvar clipped[-10,10]. Control decodes mu with no noise or KL.',
    inference='All arms deterministically decode posterior mean mu; stochastic reconstruction only during VAE training. Not an MC predictive likelihood score.',
    noise_rng='Independent CPU Generator seed310000+seed emits200int64noise_seeds per epoch; device Generator draws iid standard-normal epsilon, same stream across VAE arms.',
    scoring='Signed mean-reconstruction residual replaces compact member of original3AE RMS3 agreement. No new scale or scoreblend; threshold.06,border8,closing3,area12,elongation1.5 and geometry policy fixed.',
    diagnostics='Epoch first32 training/held clean mean reconstruction; final all800/200. First32 fitting images: per-element KL,posterior variance,mean-square mu,imagewise mu variance,active channels(variance>.0001),logvar clipping fraction.',
    interpretation='Weighted diagonal Gaussian spatial VAE adaptation with 5epoch KL warmup; not a reproduction or a normalized evidence/lhood comparison. Nonzero KL alone cannot prove useful latents.')
GATES=dict(base.GATES,minimum_selected_active_channels=1,minimum_selected_mean_kl=.00001)
sha=base.sha;components=base.components;fit_models=base.fit_models;counts=base.counts
export_models=base.export_models;restore_models=base.restore_models;paired=base.paired;base_score=base.base_score


def guard():
    forbidden=(ROOT/'data/Class8/Test').resolve()
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,Path)):
            try:p=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
            except (ValueError,OSError):return
            if p==forbidden or forbidden in p.parents:raise RuntimeError('Round31 forbids official Test access.')
    sys.addaudithook(audit)


def precision():
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False


def directory(arm,seed):return OUT/f"{ARMS[arm]['name']}_seed{seed}"
def cache_dir(arm,seed):return CACHE/directory(arm,seed).name


class SpatialVAE(torch.nn.Module):
    def __init__(self):
        super().__init__();backbone=controls.DropoutAutoencoder(0.)
        self.encoder=backbone.encoder;self.mu=torch.nn.Conv2d(128,16,1);self.logvar=torch.nn.Conv2d(128,16,1)
        self.lift=torch.nn.Conv2d(16,128,1);self.decoder=backbone.decoder
        # Start at unit posterior variance; gradients can immediately learn uncertainty.
        torch.nn.init.zeros_(self.logvar.weight);torch.nn.init.zeros_(self.logvar.bias)
    def encode(self,x):
        h=self.encoder(x);return self.mu(h),self.logvar(h).clamp(-10,10)
    def decode(self,z):return self.decoder(self.lift(z))
    def forward(self,x):return self.decode(self.encode(x)[0])


def reparameterize(mu,logvar,seed):
    g=torch.Generator(device=mu.device).manual_seed(int(seed))
    epsilon=torch.randn(mu.shape,device=mu.device,dtype=mu.dtype,generator=g)
    return mu+torch.exp(.5*logvar)*epsilon


def kl_divergence(mu,logvar):return .5*(mu.square()+logvar.exp()-1-logvar).mean()


@torch.inference_mode()
def reference_diagnostics(model,images):
    model.eval();device=next(model.parameters()).device;mus=[];vars=[];kls=[];clipped=0;elements=0
    for start in range(0,len(images),BATCH):
        x=torch.from_numpy(np.array(images[start:start+BATCH])).to(device);mu,lv=model.encode(x)
        mus.append(mu.cpu().double().numpy());vars.append(float(lv.exp().mean()));kls.append(float(kl_divergence(mu,lv)))
        clipped+=int(((lv<=-10)|(lv>=10)).sum());elements+=lv.numel()
    mu=np.concatenate(mus);variation=mu.var(axis=0)
    return dict(mean_kl=float(np.mean(kls)),posterior_variance=float(np.mean(vars)),mu_square=float(np.mean(mu**2)),
        latent_image_variance=float(variation.mean()),active_channels=int(np.sum(variation.mean(axis=(1,2))>.0001)),
        logvar_clipping_fraction=clipped/elements,images=len(images))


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
    prior=v2.read(hw2.RESULTS/'optimization_v30/verification.json');assert prior['passed'] and prior['input_protocol_sha256']==sha(hw2.RESULTS/'optimization_v30/input_protocol.json')
    frozen=v2.read(base.v4.OUT/'frozen_selection.json')
    for n,h in frozen['checkpoint_sha256'].items():assert sha(hw2.RESULTS/n)==h,n
    inputs=[hw2.RESULTS/'splits.json',base.v4.OUT/'frozen_selection.json',hw2.RESULTS/'optimization_v30/verification.json',hw2.RESULTS/'optimization_v30/input_protocol.json',
        ORIGINAL/'validation_components.json',*[ORIGINAL/f'validation_{fs}.json' for fs in FOLDS],
        *[v2.CACHE/n for n in ['images.npy','truth.npy','denoise_seed42.npy','denoise_seed123.npy']]]
    inputs += [hw2.RESULTS/n for n in frozen['checkpoint_sha256']]+[ROOT/r['image'] for r in training]
    p=dict(source_sha256={n:sha(ROOT/n) for n in SOURCES},dependency_sha256={n:sha(ROOT/n) for n in DEPS},input_sha256={x.relative_to(ROOT).as_posix():sha(x) for x in inputs},
        config=asdict(controls.CONFIG),settings=SETTINGS,arms=ARMS,gates=GATES,training_seeds=list(SEEDS),fold_seeds=list(FOLDS),inner_seed=INNER,replication_inner_seed=INNER_REPLICATION,
        geometry_config=frozen['config'],original_checkpoint_sha256=frozen['checkpoint_sha256'],training_images=[r['image'] for r in training],validation_images=[r['image'] for r in val],
        checkpoint='Fixed final epoch20; no early stopping, validation-loss or F1 checkpoint selection.',
        nested='Two seeds x two outer5fold280/70 partitions. Inner210/70 selects matched spatial AE/weak VAE/strong VAE,then geometry refits280 and scores70. Original frozen model only a separate control. Fixed arms diagnostic.',
        replication='Only all4primary pass => repeat inner23120 before adoption. No Test in this round.',
        adaptation='Diagonal Gaussian spatial latent,weighted KL,5epoch linear warmup,MSE,normal-only training. Matched deterministic spatial AE controls architecture changes. Not exact original VAE reproduction.',
        technical_reference='https://arxiv.org/abs/1312.6114',official_test_loaded=False,official_test_evaluation_rounds=5,neural_training=True,
        limitations='Same350 Train validation images reused extensively; partitions overlap; bootstrap excludes adaptive tuning history and fold dependence. Geometry uses weak fitting labels,whole pipeline supervised. Small clean MSE gap does not establish no overfitting. Spatial KL and active-channel checks cannot rule out all posterior collapse or uninformative latents.')
    hw2.write_json(path,p);print(dict(frozen_betas=[a['beta'] for a in ARMS]),flush=True);return p


def train(arm,seed,training,normal):
    p=prepare();d=directory(arm,seed);d.mkdir(parents=True,exist_ok=True)
    if (d/'training_result.json').exists():assert v2.read(d/'training_result.json')['checkpoint_sha256']==sha(d/'last.pt');return
    assert not (d/'history.json').exists(),'Preserve interrupted training before restarting.'
    precision();hw2.seed_everything(seed);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=SpatialVAE().to(device);initial=controls.weights_sha(model.state_dict())
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    order=torch.Generator().manual_seed(seed);random=torch.Generator().manual_seed(310000+seed);history=[];began=time.time();weight=ARMS[arm]['beta']
    for epoch in range(1,EPOCHS+1):
        start_epoch=time.time();model.train();indices=torch.randperm(800,generator=order).numpy();oh=hashlib.sha256(indices.tobytes()).hexdigest()
        draws=torch.randint(0,2**31-1,(200,),generator=random,dtype=torch.int64);total=np.zeros(3)
        for k,start in enumerate(range(0,800,BATCH)):
            x=torch.from_numpy(training[indices[start:start+BATCH]]).to(device);optimizer.zero_grad(set_to_none=True)
            mu,lv=model.encode(x);z=reparameterize(mu,lv,draws[k]) if weight>0 else mu
            mse=F.mse_loss(model.decode(z),x);penalty=kl_divergence(mu,lv) if weight>0 else mse.new_zeros(())
            loss=mse+weight*min(epoch/5,1)*penalty
            assert torch.isfinite(loss);loss.backward();optimizer.step();total+=np.array([float(loss.detach()),float(mse.detach()),float(penalty.detach())])*len(x)
        fit=hw2.reconstruction_metrics(model,training[:32],device);held=hw2.reconstruction_metrics(model,normal[:32],device)
        row=dict(epoch=epoch,training_objective=total[0]/800,training_mse_term=total[1]/800,training_kl_term=total[2]/800,
            normal_training_probe=fit,normal_held_probe=held,normal_probe_mse_gap_ratio=held['mse']/fit['mse']-1,
            minibatch_order_sha256=oh,noise_seed_sha256=hashlib.sha256(draws.numpy().tobytes()).hexdigest(),seconds=time.time()-start_epoch)
        history.append(row);hw2.write_json(d/'history.json',history);print(json.dumps(dict(arm=arm,training_seed=seed,**row)),flush=True)
    torch.save(dict(state_dict=model.cpu().state_dict(),seed=seed,arm=arm,epoch=20,beta=weight,settings=SETTINGS,initial_weights_sha256=initial),d/'last.pt');model.to(device)
    fit=hw2.reconstruction_metrics(model,training,device);held=hw2.reconstruction_metrics(model,normal,device);diagnostic=reference_diagnostics(model,training[:32])
    r=dict(seed=seed,arm=arm,selected_epoch=20,beta=weight,parameters=sum(q.numel() for q in model.parameters()),initial_weights_sha256=initial,
        checkpoint_sha256=sha(d/'last.pt'),history_sha256=sha(d/'history.json'),input_protocol_sha256=sha(OUT/'input_protocol.json'),source_sha256=sha(__file__),
        clean_eval_training=fit,clean_eval_validation_normal=held,eval_normal_mse_gap_ratio=held['mse']/fit['mse']-1,diagnostics=diagnostic,seconds=time.time()-began,official_test_loaded=False)
    hw2.write_json(d/'training_result.json',r);print(dict(finished=d.name,normal_gap=r['eval_normal_mse_gap_ratio'],diagnostics=diagnostic),flush=True);del model;torch.cuda.empty_cache()


@torch.inference_mode()
def signed(arm,seed):
    d=directory(arm,seed);target=cache_dir(arm,seed);target.mkdir(parents=True,exist_ok=True);meta=d/'residual_cache.json'
    if meta.exists():assert v2.read(meta)['signed_sha256']==sha(target/'signed.npy');return
    precision();device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=SpatialVAE().to(device)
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
                    minimum_active_channels=min(results[j]['diagnostics']['active_channels'] for j in selected),
                    minimum_mean_kl=min(results[j]['diagnostics']['mean_kl'] for j in selected)))
    return rows


def gate(rows):
    primary=[r for r in rows if r['arm']=='primary'];assert len(primary)==4
    return all(r['difference_matched']>.003 and r['difference_original']>.003 and r['paired_matched_95'][0]>0 and r['paired_original_95'][0]>0 and r['maximum_fit_minus_held']<.10 and r['neural_normal_mse_gap_ratio']<.10
        and r['normal_false_images']<=min(r['matched_normal_false_images'],r['original_normal_false_images']) and r['minimum_active_channels']>=1 and r['minimum_mean_kl']>=.00001 for r in primary)


def run():
    precision();prepare();splits=v2.read(hw2.RESULTS/'splits.json');training,_=hw2.load_arrays(splits['train_normal'],512,masks=False);normal=np.load(v2.CACHE/'images.npy',mmap_mode='r')[:200,None]
    for seed in SEEDS:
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

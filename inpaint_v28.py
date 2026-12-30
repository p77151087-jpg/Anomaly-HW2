"""Normal-only masked reconstruction AE and preregistered nested Train comparison.

RIAD-inspired inpainting task using our retained compact AE, not a reproduction
of RIAD's architecture, mask distribution or losses. Official Test is forbidden.
"""
from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import patch_memory_v27 as previous

base=previous.base;hw2=previous.hw2;v2=previous.v2;multi=previous.multi;controls=base.controls
ROOT=hw2.ROOT;OUT=hw2.RESULTS/'optimization_v28';CACHE=ROOT/'.cache/inpaint_v28'
SEEDS=(42,123);FOLDS=previous.FOLDS;INNER=2820;INNER_REPLICATION=22820;ORIGINAL=previous.ORIGINAL
EPOCHS=20;BLOCK=16;OFFSETS=((0,0),(8,8));BATCH=4
ARMS=[dict(index=0,name='original'),dict(index=1,name='matched_mse'),dict(index=2,name='inpaint_replacement'),dict(index=3,name='original90_inpaint10')]
SOURCES=['inpaint_v28.py','qa/preflight_inpaint28.py','scripts/check_round28.py','scripts/run_round28.py']
DEPS=previous.DEPS+['patch_memory_v27.py','scripts/check_round27.py']
SETTINGS=dict(architecture='same Compact AE as retained Round12 p0; 518129 parameters, no dropout,1inputchannel',
    training='800 normal images,512x512; same seed,initial weights,minibatch order,Adam.001,batch4,AMP as retained p0;20 fixedepochs',
    mask='16x16 blocks,2x2 periodic four phases; one independently drawn phase and x/yshift0..15 per training image; filled0.5;25%pixels hidden',
    mask_rng='independent CPU torch.Generator seed280000+training_seed; each minibatch randint(0,16,(N,3)),firstcolumn modulo4',
    objective='MSE on hidden pixels only,mean over total masked pixels; no real anomaly images or labels',
    inference='four complementary phases per offset(0,0) and(8,8); each pixel retains only prediction made while it was masked; average two reconstructions',
    diagnostics='each epoch first32 train normals and first32 held normals with same8pass inference; final all800train and200held; no checkpoint selection',
    scoring='replace original AE signed residual in retained3AE agreement; RMS3 border8; q99.9 trainingnormal first128 ratio to originalscore,interior8 every4pixels',
    comparison='original,matchedMSE,inpaint replacement,90%original+10%inpaint by inner selection; fixed-arm rows diagnostic')
GATES=dict(base.GATES)
sha=base.sha;fit_models=base.fit_models;counts=base.counts;export_models=base.export_models;restore_models=base.restore_models
components=base.components;paired=base.paired

def directory(seed):return OUT/f'inpaint_seed{seed}'
def matched(seed):return controls.OUT/controls.name(0.,seed)
def matched_cache(seed):return controls.CACHE/controls.name(0.,seed)

def guard():
    forbidden=(ROOT/'data/Class8/Test').resolve()
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,Path)):
            try:p=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
            except (ValueError,OSError):return
            if p==forbidden or forbidden in p.parents:raise RuntimeError('Round28 forbids official Test access.')
    sys.addaudithook(audit)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True);path=OUT/'input_protocol.json'
    if path.exists():
        p=v2.read(path)
        for n,h in {**p['source_sha256'],**p['dependency_sha256'],**p['input_sha256']}.items():assert sha(ROOT/n)==h,n
        assert p['settings']==SETTINGS and p['arms']==ARMS and p['gates']==GATES
        return p
    prior=v2.read(previous.OUT/'verification.json');assert prior['passed'] and prior['input_protocol_sha256']==sha(previous.OUT/'input_protocol.json')
    old=v2.read(hw2.RESULTS/'optimization_v26/input_protocol.json')
    for n,h in {**old['source_sha256'],**old['dependency_sha256'],**old['input_sha256']}.items():assert sha(ROOT/n)==h,n
    splits=v2.read(hw2.RESULTS/'splits.json');train=splits['train_normal'];val=splits['validation_normal']+splits['validation_defective']
    assert len(train)==800 and len(val)==350 and all(not r['defective'] and not r['mask'] for r in train)
    assert {r['image'] for r in train}.isdisjoint(r['image'] for r in val)
    inputs=[previous.OUT/'verification.json',previous.OUT/'input_protocol.json']
    for seed in SEEDS:
        d=matched(seed);inputs.extend([d/'last.pt',d/'training_result.json',d/'history.json',d/'validation_components.json',matched_cache(seed)/'signed.npy'])
        inputs.extend(d/f'validation_{fs}.json' for fs in FOLDS)
        r=v2.read(d/'training_result.json');assert r['checkpoint_sha256']==sha(d/'last.pt')
    p=dict(source_sha256={n:sha(ROOT/n) for n in SOURCES},dependency_sha256={n:sha(ROOT/n) for n in DEPS},
        input_sha256={**old['input_sha256'],**{n.relative_to(ROOT).as_posix():sha(n) for n in inputs}},
        settings=SETTINGS,arms=ARMS,gates=GATES,training_seeds=list(SEEDS),fold_seeds=list(FOLDS),inner_seed=INNER,replication_inner_seed=INNER_REPLICATION,
        geometry_config=old['geometry_config'],training_images=[r['image'] for r in train],validation_images=[r['image'] for r in val],
        normal_calibration_images=[r['image'] for r in train[:128]],technical_reference='https://doi.org/10.1016/j.patcog.2020.107706',
        adaptation='RIAD-inspired hidden-pixel reconstruction. Existing compact AE,periodic masks,MSE only and8pass inference differ from RIAD; not a paper reproduction.',
        nested='Inner210/70 selects among4 arms; refit frozen geometry outer280,score70; two training seeds and two5fold partitions. Only all4primary pass triggers inner22820 replication.',
        official_test_loaded=False,official_test_evaluation_rounds=5,neural_training=True,
        limitations='Same350 Train validation pool reused extensively; partitions overlap and paired bootstrap omits adaptive history/fold dependence. Normal train and held MSE use identical masked inference but are not directly comparable with unmasked AE MSE. Geometry uses fitting-only weak elliptical labels; whole pipeline is not unsupervised.')
    hw2.write_json(path,p);return p

def phase_mask(phase,dy,dx,device):
    yy=torch.arange(512,device=device)[None,:,None];xx=torch.arange(512,device=device)[None,None,:]
    y=(yy+torch.as_tensor(dy,device=device).reshape(-1,1,1))//BLOCK%2
    x=(xx+torch.as_tensor(dx,device=device).reshape(-1,1,1))//BLOCK%2
    return ((2*y+x)==torch.as_tensor(phase,device=device).reshape(-1,1,1))[:,None]

def hidden_input(x,mask):return torch.where(mask,x.new_tensor(.5),x)
def objective(pred,x,mask):return ((pred.float()-x.float()).square()*mask).sum()/mask.sum()

@torch.inference_mode()
def reconstruct(model,x):
    result=torch.zeros_like(x)
    for dy,dx in OFFSETS:
        part=torch.zeros_like(x)
        for phase in range(4):
            mask=phase_mask([phase],[dy],[dx],x.device)
            part+=model(hidden_input(x,mask))*mask
        result+=part/len(OFFSETS)
    return result

@torch.inference_mode()
def evaluate(model,images):
    model.eval();squared=absolute=0.;pixels=0
    device=next(model.parameters()).device
    for start in range(0,len(images),BATCH):
        x=torch.from_numpy(np.array(images[start:start+BATCH])).to(device);error=reconstruct(model,x)-x
        squared+=float(error.square().sum());absolute+=float(error.abs().sum());pixels+=x.numel()
    return dict(mse=squared/pixels,mae=absolute/pixels)

def train(seed,training,normal):
    p=prepare();d=directory(seed);d.mkdir(parents=True,exist_ok=True)
    if (d/'training_result.json').exists():assert v2.read(d/'training_result.json')['checkpoint_sha256']==sha(d/'last.pt');return
    assert not (d/'history.json').exists(),'Preserve interrupted training before any restart.'
    hw2.seed_everything(seed);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=controls.DropoutAutoencoder(0.).to(device)
    initial=controls.weights_sha(model.state_dict());control=v2.read(matched(seed)/'training_result.json');assert initial==control['initial_weights_sha256']
    old=v2.read(matched(seed)/'history.json');optimizer=torch.optim.Adam(model.parameters(),lr=.001);scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    order=torch.Generator().manual_seed(seed);random=torch.Generator().manual_seed(280000+seed);history=[];started=time.time()
    for epoch in range(1,21):
        began=time.time();model.train();indices=torch.randperm(800,generator=order).numpy();oh=hashlib.sha256(indices.tobytes()).hexdigest();assert oh==old[epoch-1]['minibatch_order_sha256']
        mh=hashlib.sha256();total=0.
        for start in range(0,800,BATCH):
            x=torch.from_numpy(training[indices[start:start+BATCH]]).to(device);draw=torch.randint(0,16,(len(x),3),generator=random)
            mh.update(draw.numpy().tobytes());mask=phase_mask(draw[:,0]%4,draw[:,1],draw[:,2],device);optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=device.type=='cuda'):
                loss=objective(model(hidden_input(x,mask)),x,mask)
            assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.step(optimizer);scaler.update();total+=float(loss.detach())*len(x)
        fit=evaluate(model,training[:32]);held=evaluate(model,normal[:32]);row=dict(epoch=epoch,masked_training_objective=total/800,training_normal_probe=fit,held_normal_probe=held,
            normal_probe_mse_gap_ratio=held['mse']/fit['mse']-1,minibatch_order_sha256=oh,mask_draw_sha256=mh.hexdigest(),seconds=time.time()-began)
        history.append(row);hw2.write_json(d/'history.json',history);print(json.dumps(dict(training_seed=seed,**row)),flush=True)
    torch.save(dict(state_dict=model.cpu().state_dict(),seed=seed,epoch=20,settings=SETTINGS,initial_weights_sha256=initial),d/'last.pt');model.to(device)
    fit=evaluate(model,training);held=evaluate(model,normal)
    r=dict(seed=seed,selected_epoch=20,parameters=sum(q.numel() for q in model.parameters()),initial_weights_sha256=initial,checkpoint_sha256=sha(d/'last.pt'),history_sha256=sha(d/'history.json'),
        input_protocol_sha256=sha(OUT/'input_protocol.json'),source_sha256=sha(__file__),inpaint_eval_training=fit,inpaint_eval_validation_normal=held,
        eval_normal_mse_gap_ratio=held['mse']/fit['mse']-1,seconds=time.time()-started,official_test_loaded=False)
    hw2.write_json(d/'training_result.json',r);del model;torch.cuda.empty_cache()

def load_model(seed,device):
    state=torch.load(directory(seed)/'last.pt',map_location='cpu',weights_only=True);model=controls.DropoutAutoencoder(0.).to(device);model.load_state_dict(state['state_dict']);return model.eval()

@torch.inference_mode()
def residuals(seed):
    prepare();d=CACHE/f'seed{seed}';d.mkdir(exist_ok=True);meta=OUT/f'score_{seed}.json'
    if meta.exists():
        for n,h in v2.read(meta)['cache_sha256'].items():assert sha(d/n)==h,n
        return
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=load_model(seed,device)
    normal=np.load(base.NORMAL_SOURCE/'normal_images.npy',mmap_mode='r');val=np.load(v2.CACHE/'images.npy',mmap_mode='r')
    for group,images in [('normal',normal),('validation',val)]:
        dst=np.lib.format.open_memmap(d/f'{group}_signed.npy',mode='w+',dtype=np.float32,shape=images.shape)
        for start in range(0,len(images),BATCH):
            x=torch.from_numpy(np.array(images[start:start+BATCH,None])).to(device);dst[start:start+len(x)]=(reconstruct(model,x)-x)[:,0].cpu().numpy()
        dst.flush()
    nr=np.load(d/'normal_signed.npy',mmap_mode='r');old=np.load(base.NORMAL_SOURCE/'normal_residuals.npy',mmap_mode='r');a=[];b=[]
    for i in range(128):a.extend(base.base_score([r[i] for r in old])[8:-8:4,8:-8:4].ravel());b.extend(base.base_score([nr[i],old[1,i],old[2,i]])[8:-8:4,8:-8:4].ravel())
    scale=float(np.quantile(a,.999)/np.quantile(b,.999));assert np.isfinite(scale) and scale>0
    hw2.write_json(meta,dict(normalizer=scale,cache_sha256={n:sha(d/n) for n in ['normal_signed.npy','validation_signed.npy']},checkpoint_sha256=sha(directory(seed)/'last.pt'),official_test_loaded=False))
    del model;torch.cuda.empty_cache()

def score_for(arm,pixel,matched_signed,new_signed,a,b,scale):
    if arm==0:score=v2.score_map(pixel,'squared',3,8)
    elif arm==1:score=base.base_score([matched_signed,a,b])
    else:
        score=scale*base.base_score([new_signed,a,b])
        if arm==3:score=.9*v2.score_map(pixel,'squared',3,8)+.1*score
    score[:8]=score[-8:]=0;score[:,:8]=score[:,-8:]=0;return score

def extract(seed):
    prepare();labels=v2.read(ORIGINAL/'validation_components.json');pix=np.load(v2.CACHE/'ensemble.npy',mmap_mode='r')
    a,b=[np.load(v2.CACHE/f'denoise_seed{s}.npy',mmap_mode='r') for s in SEEDS];old=np.load(matched_cache(seed)/'signed.npy',mmap_mode='r');new=np.load(CACHE/f'seed{seed}/validation_signed.npy',mmap_mode='r');scale=v2.read(OUT/f'score_{seed}.json')['normalizer']
    for arm in range(4):
        path=OUT/f'components_{seed}_{arm}.json'
        if path.exists():continue
        entries=[]
        for i,entry in enumerate(labels):
            found=components(score_for(arm,pix[i],old[i],new[i],a[i],b[i],scale),(a[i]+b[i])/2)
            e=dict(image=entry['image'],defective=entry['defective'],components=found)
            if 'label_geometry' in entry:
                e['label_geometry']=entry['label_geometry']
                if found:e['diagnostic_nearest_component']=int(np.argmin([np.linalg.norm(np.asarray(c['center'])-e['label_geometry']['center']) for c in found]))
            entries.append(e)
        hw2.write_json(path,entries)
        if arm==0:assert entries==labels
        if arm==1:assert entries==v2.read(matched(seed)/'validation_components.json')

def validate(seed,fs,inner=INNER):
    p=prepare();path=OUT/f'validation_{seed}_{fs}_{inner}.json'
    if path.exists():return
    entries=[v2.read(OUT/f'components_{seed}_{j}.json') for j in range(4)];truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r');labels=np.array([e['defective'] for e in entries[0]]);cfg=p['geometry_config']
    report=dict(training_seed=seed,fold_seed=fs,inner_seed=inner,input_protocol_sha256=sha(OUT/'input_protocol.json'),folds=[],official_test_loaded=False)
    for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=fs).split(entries[0],labels)):
        a,b=train_test_split(fit,test_size=.25,stratify=labels[fit],random_state=inner+fold);history=[];rows=[]
        for j in range(4):
            model=fit_models(entries[j],a,cfg);c=counts(entries[j],truth,b,model,cfg);history.append(dict(candidate_index=j,inner_counts=c.tolist(),inner_f1=hw2.confusion_metrics(*c.sum(0))['f1'],models=export_models(model)))
        selected=max(history,key=lambda q:q['inner_f1'])['candidate_index']
        for j in range(4):
            model=fit_models(entries[j],fit,cfg);hc=counts(entries[j],truth,held,model,cfg);fc=counts(entries[j],truth,fit,model,cfg)
            rows.append(dict(candidate_index=j,held_out_counts=hc.tolist(),fitting_counts=fc.tolist(),held_out=hw2.confusion_metrics(*hc.sum(0)),fitting=hw2.confusion_metrics(*fc.sum(0)),models=export_models(model)))
        report['folds'].append(dict(fold=fold,fitting_indices=fit.tolist(),held_out_indices=held.tolist(),inner_fitting_indices=a.tolist(),inner_validation_indices=b.tolist(),inner_history=history,selected_index=selected,candidates=rows,original_counts=rows[0]['held_out_counts']))
        hw2.write_json(OUT/f'progress_{seed}_{fs}_{inner}.json',report);print(dict(training_seed=seed,partition=fs,fold=fold,selected_arm=selected,held_f1=rows[selected]['held_out']['f1']),flush=True)
    hw2.write_json(path,report)

def summaries(inner=INNER):
    rows=[]
    for seed in SEEDS:
        gap=v2.read(directory(seed)/'training_result.json')['eval_normal_mse_gap_ratio']
        for fs in FOLDS:
            report=v2.read(OUT/f'validation_{seed}_{fs}_{inner}.json');original=np.zeros((350,4),np.int64);matched_c=np.zeros_like(original)
            for f in report['folds']:original[f['held_out_indices']]=f['original_counts'];matched_c[f['held_out_indices']]=f['candidates'][1]['held_out_counts']
            of=hw2.confusion_metrics(*original.sum(0))['f1'];mf=hw2.confusion_metrics(*matched_c.sum(0))['f1']
            for arm in ['primary',0,1,2,3]:
                c=np.zeros_like(original);gaps=[];selected=[]
                for f in report['folds']:
                    j=f['selected_index'] if arm=='primary' else arm;v=f['candidates'][j];c[f['held_out_indices']]=v['held_out_counts'];gaps.append(v['fitting']['f1']-v['held_out']['f1']);selected.append(j)
                metric=hw2.confusion_metrics(*c.sum(0));rows.append(dict(arm=str(arm),training_seed=seed,fold_seed=fs,inner_seed=inner,held_out=metric,original_f1=of,matched_control_f1=mf,
                    difference_original=metric['f1']-of,difference_matched=metric['f1']-mf,paired_original_95=paired(original,c),paired_matched_95=paired(matched_c,c),maximum_fit_minus_held=max(gaps),selected_indices=selected,
                    normal_false_images=int(np.sum(c[:200,1]>0)),original_normal_false_images=int(np.sum(original[:200,1]>0)),matched_normal_false_images=int(np.sum(matched_c[:200,1]>0)),neural_normal_mse_gap_ratio=gap))
    return rows

gate=base.gate
def run():
    prepare();splits=v2.read(hw2.RESULTS/'splits.json');training,_=hw2.load_arrays(splits['train_normal'],512,masks=False);normal=np.load(v2.CACHE/'images.npy',mmap_mode='r')[:200,None]
    for seed in SEEDS:train(seed,training,normal);residuals(seed)
    del training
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
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','run']);args=parser.parse_args();guard()
    with threadpool_limits(2):
        if args.command=='prepare':prepare()
        else:run()

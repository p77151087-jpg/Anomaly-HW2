"""Independent masked reconstruction, training provenance and nested dense-mask audit."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import inpaint_v28 as new
from scripts import check_round25 as independent

@torch.inference_mode()
def independently_reconstruct(model,x):
    yy,xx=np.mgrid[:512,:512];total=torch.zeros_like(x)
    for dy,dx in [(0,0),(8,8)]:
        grid=2*((yy+dy)//16%2)+(xx+dx)//16%2;whole=torch.zeros_like(x)
        for phase in range(4):
            mask=torch.from_numpy(grid==phase).to(x.device)[None,None];input=x.clone();input.masked_fill_(mask,.5)
            pred=model(input);whole=torch.where(mask,pred,whole)
        total+=whole*.5
    return total

@torch.inference_mode()
def independent_mse(model,images):
    sums=np.zeros(2,np.float64);pixels=0;device=next(model.parameters()).device
    for start in range(0,len(images),4):
        x=torch.from_numpy(np.array(images[start:start+4])).to(device);e=(independently_reconstruct(model,x)-x).cpu().numpy().astype(np.float64)
        sums += [np.square(e).sum(),np.abs(e).sum()];pixels+=e.size
    return dict(mse=float(sums[0]/pixels),mae=float(sums[1]/pixels))

def independent_rows(inner):
    rows=[]
    for seed in new.SEEDS:
        gap=new.v2.read(new.directory(seed)/'training_result.json')['eval_normal_mse_gap_ratio']
        for fs in new.FOLDS:
            report=new.v2.read(new.OUT/f'validation_{seed}_{fs}_{inner}.json');original=np.zeros((350,4),np.int64);matched=np.zeros_like(original)
            for f in report['folds']:original[f['held_out_indices']]=f['original_counts'];matched[f['held_out_indices']]=f['candidates'][1]['held_out_counts']
            of=independent.metric(original.sum(0))['f1'];mf=independent.metric(matched.sum(0))['f1']
            for arm in ['primary',0,1,2,3]:
                c=np.zeros_like(original);gaps=[];selected=[]
                for f in report['folds']:
                    j=f['selected_index'] if arm=='primary' else arm;v=f['candidates'][j];c[f['held_out_indices']]=v['held_out_counts'];selected.append(j)
                    gaps.append(independent.metric(np.asarray(v['fitting_counts']).sum(0))['f1']-independent.metric(np.asarray(v['held_out_counts']).sum(0))['f1'])
                metric=independent.metric(c.sum(0));rows.append(dict(arm=str(arm),training_seed=seed,fold_seed=fs,inner_seed=inner,held_out=metric,original_f1=of,matched_control_f1=mf,
                    difference_original=metric['f1']-of,difference_matched=metric['f1']-mf,paired_original_95=independent.bootstrap(original,c),paired_matched_95=independent.bootstrap(matched,c),maximum_fit_minus_held=max(gaps),selected_indices=selected,
                    normal_false_images=int(np.sum(c[:200,1]>0)),original_normal_false_images=int(np.sum(original[:200,1]>0)),matched_normal_false_images=int(np.sum(matched[:200,1]>0)),neural_normal_mse_gap_ratio=gap))
    return rows

@torch.inference_mode()
def main():
    new.guard();p=new.prepare();digest=new.sha(new.OUT/'input_protocol.json');pre=new.v2.read(new.OUT/'preflight.json');assert pre['passed'] and pre['input_protocol_sha256']==digest
    splits=new.v2.read(new.hw2.RESULTS/'splits.json');training,_=new.hw2.load_arrays(splits['train_normal'],512,masks=False)
    images=np.load(new.v2.CACHE/'images.npy',mmap_mode='r');truth=np.load(new.v2.CACHE/'truth.npy',mmap_mode='r');normal=images[:200,None]
    raw_cal=np.load(new.base.NORMAL_SOURCE/'normal_images.npy',mmap_mode='r');assert np.array_equal(training[:128,0],raw_cal)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');training_audit=[];fresh_error=0.;inference_error=0.
    oldrs=np.load(new.base.NORMAL_SOURCE/'normal_residuals.npy',mmap_mode='r')
    for seed in new.SEEDS:
        d=new.directory(seed);r=new.v2.read(d/'training_result.json');h=new.v2.read(d/'history.json');state=torch.load(d/'last.pt',map_location='cpu',weights_only=True)
        assert r['source_sha256']==new.sha(new.ROOT/'inpaint_v28.py') and r['input_protocol_sha256']==digest
        assert r['history_sha256']==new.sha(d/'history.json') and r['checkpoint_sha256']==new.sha(d/'last.pt')
        assert state['settings']==new.SETTINGS and state['epoch']==r['selected_epoch']==20 and len(h)==20
        new.hw2.seed_everything(seed);model=new.controls.DropoutAutoencoder(0.).to(device)
        assert new.controls.weights_sha(model.state_dict())==r['initial_weights_sha256']==state['initial_weights_sha256']==new.v2.read(new.matched(seed)/'training_result.json')['initial_weights_sha256']
        assert sum(q.numel() for q in model.parameters())==r['parameters']==518129
        order=torch.Generator().manual_seed(seed);random=torch.Generator().manual_seed(280000+seed);old=new.v2.read(new.matched(seed)/'history.json')
        for epoch,row in enumerate(h,1):
            indices=torch.randperm(800,generator=order).numpy();assert row['epoch']==epoch and hashlib.sha256(indices.tobytes()).hexdigest()==row['minibatch_order_sha256']==old[epoch-1]['minibatch_order_sha256']
            mh=hashlib.sha256()
            for _ in range(200):mh.update(torch.randint(0,16,(4,3),generator=random).numpy().tobytes())
            assert mh.hexdigest()==row['mask_draw_sha256'] and np.isfinite([row['masked_training_objective'],row['training_normal_probe']['mse'],row['held_normal_probe']['mse']]).all()
        model.load_state_dict(state['state_dict']);model.eval();measured=[]
        for array,saved in [(training,r['inpaint_eval_training']),(normal,r['inpaint_eval_validation_normal'])]:
            actual=independent_mse(model,array)
            for key in actual:assert np.isclose(actual[key],saved[key],rtol=3e-6,atol=1e-10)
            measured.append(actual['mse'])
        gap=measured[1]/measured[0]-1;assert np.isclose(gap,r['eval_normal_mse_gap_ratio'],atol=3e-6)
        meta=new.v2.read(new.OUT/f'score_{seed}.json');assert meta['checkpoint_sha256']==r['checkpoint_sha256']
        for n,hh in meta['cache_sha256'].items():assert new.sha(new.CACHE/f'seed{seed}'/n)==hh
        ns=np.load(new.CACHE/f'seed{seed}/normal_signed.npy',mmap_mode='r');vs=np.load(new.CACHE/f'seed{seed}/validation_signed.npy',mmap_mode='r')
        for array,index,cache in [(raw_cal,0,ns),(raw_cal,124,ns),(images,0,vs),(images,196,vs),(images,200,vs),(images,346,vs)]:
            x=torch.from_numpy(np.array(array[index:index+4,None])).to(device);manual=independently_reconstruct(model,x)
            inference_error=max(inference_error,float((manual-new.reconstruct(model,x)).abs().max()))
            fresh=(manual-x)[:,0].cpu().numpy();fresh_error=max(fresh_error,float(np.max(np.abs(fresh-cache[index:index+len(x)]))))
        qa=[];qb=[]
        for i in range(128):qa.extend(new.base.base_score([rr[i] for rr in oldrs])[8:-8:4,8:-8:4].ravel());qb.extend(new.base.base_score([ns[i],oldrs[1,i],oldrs[2,i]])[8:-8:4,8:-8:4].ravel())
        assert float(np.quantile(qa,.999)/np.quantile(qb,.999))==meta['normalizer']
        training_audit.append(dict(seed=seed,epochs_verified=20,initialization_matched=True,orders_verified=20,mask_draw_hashes_verified=20,normal_mse_gap_ratio=gap));del model
    assert fresh_error<1e-4 and inference_error==0;del training;torch.cuda.empty_cache()
    original=new.v2.read(new.ORIGINAL/'validation_components.json');labels=np.array([e['defective'] for e in original]);assert labels.tolist()==[False]*200+[True]*150
    aa,bb=[np.load(new.v2.CACHE/f'denoise_seed{s}.npy',mmap_mode='r') for s in new.SEEDS];pix=np.load(new.v2.CACHE/'ensemble.npy',mmap_mode='r');entries={};component_count=0
    for seed in new.SEEDS:
        entries[seed]=[new.v2.read(new.OUT/f'components_{seed}_{j}.json') for j in range(4)];assert entries[seed][0]==original and entries[seed][1]==new.v2.read(new.matched(seed)/'validation_components.json')
        old=np.load(new.matched_cache(seed)/'signed.npy',mmap_mode='r');rs=np.load(new.CACHE/f'seed{seed}/validation_signed.npy',mmap_mode='r');scale=new.v2.read(new.OUT/f'score_{seed}.json')['normalizer']
        for j in range(4):
            for i,e in enumerate(entries[seed][j]):
                if j==0:score=new.v2.score_map(pix[i],'squared',3,8)
                elif j==1:score=new.base.base_score([old[i],aa[i],bb[i]])
                else:
                    score=scale*new.base.base_score([rs[i],aa[i],bb[i]])
                    if j==3:score=.9*new.v2.score_map(pix[i],'squared',3,8)+.1*score
                score[:8]=score[-8:]=0;score[:,:8]=score[:,-8:]=0
                assert new.components(score,(aa[i]+bb[i])/2)==e['components'] and e['image']==original[i]['image'] and e.get('label_geometry')==original[i].get('label_geometry');component_count+=1
    summary=new.v2.read(new.OUT/'summary.json');assert summary['rows']==independent_rows(new.INNER) and summary['first_gate_passed']==independent.independent_gate(summary['rows'])
    inner_count=held_count=fit_count=origin_count=matched_count=0;cfg=p['geometry_config'];inners=[new.INNER]+([new.INNER_REPLICATION] if summary['first_gate_passed'] else [])
    for inner in inners:
        for seed in new.SEEDS:
            for fs in new.FOLDS:
                report=new.v2.read(new.OUT/f'validation_{seed}_{fs}_{inner}.json');assert report['input_protocol_sha256']==digest and not report['official_test_loaded']
                old=new.v2.read(new.ORIGINAL/f'validation_{fs}.json');matched=new.v2.read(new.matched(seed)/f'validation_{fs}.json');seen=[]
                for fold,(fit,held),origin,control in zip(report['folds'],StratifiedKFold(5,shuffle=True,random_state=fs).split(original,labels),old['folds'],matched['folds']):
                    a,b=train_test_split(fit,test_size=.25,stratify=labels[fit],random_state=inner+fold['fold'])
                    assert fold['fitting_indices']==fit.tolist() and fold['held_out_indices']==held.tolist() and fold['inner_fitting_indices']==a.tolist() and fold['inner_validation_indices']==b.tolist()
                    assert set(a).isdisjoint(b) and set(fit).isdisjoint(held);seen.extend(held.tolist());assert fold['selected_index']==max(fold['inner_history'],key=lambda x:x['inner_f1'])['candidate_index']
                    for j in range(4):
                        ee=entries[seed][j];ii=fold['inner_history'][j];oo=fold['candidates'][j]
                        assert new.export_models(new.fit_models(ee,a,cfg))==ii['models'] and new.export_models(new.fit_models(ee,fit,cfg))==oo['models']
                        inner_count+=independent.verify_predictions(ee,truth,b,ii['models'],cfg,ii['inner_counts']);held_count+=independent.verify_predictions(ee,truth,held,oo['models'],cfg,oo['held_out_counts']);fit_count+=independent.verify_predictions(ee,truth,fit,oo['models'],cfg,oo['fitting_counts'])
                        assert independent.metric(np.asarray(ii['inner_counts']).sum(0))['f1']==ii['inner_f1'] and independent.metric(np.asarray(oo['held_out_counts']).sum(0))==oo['held_out'] and independent.metric(np.asarray(oo['fitting_counts']).sum(0))==oo['fitting']
                    assert fold['original_counts']==origin['held_out_counts']==fold['candidates'][0]['held_out_counts'];origin_count+=len(held)
                    assert fold['candidates'][1]['held_out_counts']==control['held_out_counts'];matched_count+=len(held)
                    print(dict(training_seed=seed,partition=fs,fold=fold['fold'],independent_held_masks=held_count),flush=True)
                assert sorted(seen)==list(range(350))
    adopted=summary['first_gate_passed']
    if adopted:
        extra=new.v2.read(new.OUT/'replication_summary.json');assert extra['rows']==independent_rows(new.INNER_REPLICATION) and extra['gate_passed']==independent.independent_gate(extra['rows']);adopted=extra['gate_passed']
    assert new.prepare()==p
    result=dict(passed=True,adopt_candidate=adopted,official_test_loaded=False,official_test_evaluation_rounds=5,neural_training=True,input_protocol_sha256=digest,source_sha256=p['source_sha256'],rows=summary['rows'],training_audit=training_audit,
        independent_masked_reconstruction_max_error=inference_error,fresh_residual_max_error=fresh_error,normal_calibration_recomputed=True,components_recomputed=component_count,
        independent_held_masks_verified=held_count,independent_inner_masks_verified=inner_count,independent_fit_masks_verified=fit_count,original_masks_verified=origin_count,matched_masks_verified=matched_count,
        original_and_matched_controls_exact=True,independent_summary_bootstrap_verified=True,inference_label_independence_verified=True,limitations=p['limitations'])
    new.hw2.write_json(new.OUT/'verification.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['rows','limitations','source_sha256']}),flush=True)

if __name__=='__main__':
    with threadpool_limits(2):main()

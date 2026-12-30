"""Independent feature samples, normalization, pointwise scores and nested masks audit."""
from pathlib import Path
import hashlib,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scipy.ndimage import zoom
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import feature_ae_v26 as new
from scripts import check_round25 as independent

def numpy_network(model,z):
    out=np.asarray(z,np.float64)
    for layer in model.net:
        if isinstance(layer,torch.nn.Linear):out=out@layer.weight.detach().cpu().numpy().astype(np.float64).T+layer.bias.detach().cpu().numpy()
        else:out=np.where(out>=0,out,.2*out)
    return out

def independent_rows(inner):
    rows=[]
    for seed in new.SEEDS:
        gap=new.v2.read(new.directory(seed)/'training_result.json')['eval_normal_mse_gap_ratio']
        for fs in new.FOLDS:
            report=new.v2.read(new.OUT/f'validation_{seed}_{fs}_{inner}.json');original=np.zeros((350,4),np.int64)
            for f in report['folds']:original[f['held_out_indices']]=f['original_counts']
            original_f1=independent.metric(original.sum(0))['f1']
            for arm in ['primary',0,1,2]:
                cc=np.zeros_like(original);gaps=[];selected=[]
                for f in report['folds']:
                    j=f['selected_index'] if arm=='primary' else arm;c=f['candidates'][j];selected.append(j)
                    cc[f['held_out_indices']]=c['held_out_counts'];gaps.append(independent.metric(np.asarray(c['fitting_counts']).sum(0))['f1']-independent.metric(np.asarray(c['held_out_counts']).sum(0))['f1'])
                metric=independent.metric(cc.sum(0));interval=independent.bootstrap(original,cc);normal=int(np.sum(original[:200,1]>0))
                rows.append(dict(arm=str(arm),training_seed=seed,fold_seed=fs,inner_seed=inner,held_out=metric,matched_control_f1=original_f1,original_f1=original_f1,
                    difference_matched=metric['f1']-original_f1,difference_original=metric['f1']-original_f1,paired_matched_95=interval,paired_original_95=interval,
                    maximum_fit_minus_held=max(gaps),selected_indices=selected,normal_false_images=int(np.sum(cc[:200,1]>0)),matched_normal_false_images=normal,original_normal_false_images=normal,neural_normal_mse_gap_ratio=gap))
    return rows

@torch.no_grad()
def main():
    new.guard();p=new.prepare();digest=new.sha(new.OUT/'input_protocol.json');pre=new.v2.read(new.OUT/'preflight.json');assert pre['passed'] and pre['input_protocol_sha256']==digest
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');encoder=new.load_encoder(device);encoder_hash=new.base.controls.weights_sha(encoder.state_dict())
    assert not encoder.training and all(not q.requires_grad for q in encoder.parameters())
    cache=new.v2.read(new.OUT/'feature_cache.json');assert cache['frozen_encoder_state_sha256']==encoder_hash
    for n,h in cache['sha256'].items():assert new.sha(new.CACHE/n)==h
    raw=np.load(new.CACHE/'training_samples.npy',mmap_mode='r');val=np.load(new.CACHE/'validation_samples.npy',mmap_mode='r');stat=new.v2.read(new.CACHE/'normalizer.json')
    flat=np.asarray(raw,dtype=np.float64).reshape(-1,96);mean=flat.mean(0);std=flat.std(0).clip(.001)
    assert np.allclose(mean,stat['mean'],rtol=1e-7,atol=1e-10) and np.allclose(std,stat['std'],rtol=1e-6,atol=1e-10);del flat
    splits=new.v2.read(new.hw2.RESULTS/'splits.json');images=np.load(new.v2.CACHE/'images.npy',mmap_mode='r');truth=np.load(new.v2.CACHE/'truth.npy',mmap_mode='r')
    # Recreate sample locations independently and replay representative complete batches.
    replay_error=0.
    for group,indices in [('training',[0,396,796]),('validation',[0,196,200,348])]:
        for start in indices:
            if group=='training':arr,_=new.hw2.load_arrays(splits['train_normal'][start:start+4],512,masks=False)
            else:arr=np.array(images[start:start+4,None])
            x=torch.from_numpy(arr).to(device);a=encoder.encoder[:8](x);b=encoder.encoder[8:12](a)
            f=torch.cat([a,torch.nn.functional.interpolate(b,size=(128,128),mode='bilinear',align_corners=False)],1).cpu().numpy()
            yy,xx=np.mgrid[2:126,2:126];pool=(yy*128+xx).ravel()
            for k in range(len(arr)):
                positions=np.random.default_rng(2600+start+k+(10000 if group=='validation' else 0)).choice(pool,512,replace=False)
                measured=f[k].reshape(96,-1)[:,positions].T;saved=(raw if group=='training' else val)[start+k]
                replay_error=max(replay_error,float(np.max(np.abs(measured-saved))))
    assert replay_error<1e-4
    training=torch.from_numpy(new.normalize(raw)).reshape(-1,96).to(device);normal=torch.from_numpy(new.normalize(val[:200])).reshape(-1,96).to(device)
    training_audit=[];formula_error=0.;fresh_error=0.
    normal_images=np.load(new.base.NORMAL_SOURCE/'normal_images.npy',mmap_mode='r');normal_rs=np.load(new.base.NORMAL_SOURCE/'normal_residuals.npy',mmap_mode='r')
    # Calibration cache corresponds exactly to the first128 raw fitting normals.
    raw_cal,_=new.hw2.load_arrays(splits['train_normal'][:128],512,masks=False);assert np.array_equal(raw_cal[:,0],normal_images);del raw_cal
    for seed in new.SEEDS:
        d=new.directory(seed);r=new.v2.read(d/'training_result.json');h=new.v2.read(d/'history.json');state=torch.load(d/'last.pt',map_location='cpu',weights_only=True)
        assert r['source_sha256']==new.sha(new.ROOT/'feature_ae_v26.py') and r['input_protocol_sha256']==digest and r['feature_cache_sha256']==new.sha(new.OUT/'feature_cache.json')
        assert r['checkpoint_sha256']==new.sha(d/'last.pt') and r['history_sha256']==new.sha(d/'history.json')
        assert state['epoch']==r['selected_epoch']==20 and state['settings']==new.SETTINGS and state['normalizer_sha256']==new.sha(new.CACHE/'normalizer.json')
        new.hw2.seed_everything(seed);model=new.FeatureAE().to(device);assert new.base.controls.weights_sha(model.state_dict())==r['initial_weights_sha256']
        assert sum(q.numel() for q in model.parameters())==r['parameters']==10960
        gen=torch.Generator().manual_seed(seed)
        assert [x['epoch'] for x in h]==list(range(1,21))
        for row in h:assert hashlib.sha256(torch.randperm(409600,generator=gen).numpy().tobytes()).hexdigest()==row['sample_order_sha256']
        model.load_state_dict(state['state_dict']);model.eval()
        # Independent sum of errors, rather than calling production evaluate.
        mse=[]
        for data,saved in [(training,r['clean_eval_training']),(normal,r['clean_eval_validation_normal'])]:
            measured=sum(float((model(x)-x).square().sum()) for x in data.split(4096))/data.numel();assert np.isclose(measured,saved['mse'],rtol=1e-6);mse.append(measured)
        gap=(mse[1]-mse[0])/mse[0];assert np.isclose(gap,r['eval_normal_mse_gap_ratio'],atol=1e-7)
        scores=new.v2.read(new.OUT/f'score_{seed}.json');assert scores['checkpoint_sha256']==r['checkpoint_sha256'] and scores['normal_calibration_images']==p['normal_calibration_images'] and scores['frozen_encoder_state_sha256']==encoder_hash
        for n,hsh in scores['cache_sha256'].items():assert new.sha(new.CACHE/f'seed{seed}'/n)==hsh
        maps=np.load(new.CACHE/f'seed{seed}/validation_scores.npy',mmap_mode='r');nmaps=np.load(new.CACHE/f'seed{seed}/normal_scores.npy',mmap_mode='r')
        for start in [0,196,200,348]:
            x=torch.from_numpy(np.array(images[start:start+4,None])).to(device);fresh=new.feature_map(encoder,model,x).cpu().numpy();fresh_error=max(fresh_error,float(np.max(np.abs(fresh-maps[start:start+len(x)]))))
            f=new.features(encoder,x).permute(0,2,3,1).cpu().numpy()[0];z=(f-mean.astype(np.float32))/np.asarray(stat['std'],np.float32)
            error=np.mean((numpy_network(model,z)-z)**2,-1);expected=np.sqrt(np.maximum(zoom(error,4,order=1,mode='nearest',grid_mode=True,prefilter=False),0))
            expected[:8]=expected[-8:]=0;expected[:,:8]=expected[:,-8:]=0
            formula_error=max(formula_error,float(np.max(np.abs(expected-fresh[0]))))
        assert fresh_error<5e-4 and formula_error<5e-4
        qa=[];qb=[]
        for i in range(128):qa.extend(new.base.base_score([rr[i] for rr in normal_rs])[8:-8:4,8:-8:4].ravel());qb.extend(nmaps[i,8:-8:4,8:-8:4].ravel())
        assert float(np.quantile(qa,.999)/np.quantile(qb,.999))==scores['normalizer']
        training_audit.append(dict(seed=seed,epochs_verified=20,parameters=10960,normal_mse_gap_ratio=gap,orders_verified=20));del model,qa,qb
    del training,normal;torch.cuda.empty_cache()
    pix=np.load(new.v2.CACHE/'ensemble.npy',mmap_mode='r');aa,bb=[np.load(new.v2.CACHE/f'denoise_seed{s}.npy',mmap_mode='r') for s in new.SEEDS]
    original=new.v2.read(new.ORIGINAL/'validation_components.json');entries={};components_count=0
    for seed in new.SEEDS:
        entries[seed]=[new.v2.read(new.OUT/f'components_{seed}_{j}.json') for j in range(3)];assert entries[seed][0]==original
        maps=np.load(new.CACHE/f'seed{seed}/validation_scores.npy',mmap_mode='r');scale=new.v2.read(new.OUT/f'score_{seed}.json')['normalizer']
        for j,arm in enumerate(new.ARMS):
            for i,e in enumerate(entries[seed][j]):
                score=(1-arm['weight'])*new.v2.score_map(pix[i],'squared',3,8)+arm['weight']*scale*maps[i]
                score[:8]=score[-8:]=0;score[:,:8]=score[:,-8:]=0
                assert new.components(score,(aa[i]+bb[i])/2)==e['components'];assert e['image']==original[i]['image'] and e.get('label_geometry')==original[i].get('label_geometry');components_count+=1
    summary=new.v2.read(new.OUT/'summary.json');assert summary['rows']==independent_rows(new.INNER) and summary['first_gate_passed']==independent.independent_gate(summary['rows'])
    labels=np.array([e['defective'] for e in original]);inners=[new.INNER]+([new.INNER_REPLICATION] if summary['first_gate_passed'] else [])
    held_count=inner_count=fit_count=origin_count=0;cfg=p['geometry_config']
    for inner in inners:
        for seed in new.SEEDS:
            for fs in new.FOLDS:
                report=new.v2.read(new.OUT/f'validation_{seed}_{fs}_{inner}.json');assert report['input_protocol_sha256']==digest and not report['official_test_loaded']
                old=new.v2.read(new.ORIGINAL/f'validation_{fs}.json');seen=[]
                for fold,(fit,held),origin in zip(report['folds'],StratifiedKFold(5,shuffle=True,random_state=fs).split(original,labels),old['folds']):
                    a,b=train_test_split(fit,test_size=.25,stratify=labels[fit],random_state=inner+fold['fold'])
                    assert fold['fitting_indices']==fit.tolist() and fold['held_out_indices']==held.tolist() and fold['inner_fitting_indices']==a.tolist() and fold['inner_validation_indices']==b.tolist()
                    assert set(a).isdisjoint(b) and set(fit).isdisjoint(held);seen.extend(held.tolist())
                    assert fold['selected_index']==max(fold['inner_history'],key=lambda q:q['inner_f1'])['candidate_index']
                    for j in range(3):
                        ee=entries[seed][j];ii=fold['inner_history'][j];oo=fold['candidates'][j]
                        assert new.export_models(new.fit_models(ee,a,cfg))==ii['models'] and new.export_models(new.fit_models(ee,fit,cfg))==oo['models']
                        inner_count+=independent.verify_predictions(ee,truth,b,ii['models'],cfg,ii['inner_counts'])
                        held_count+=independent.verify_predictions(ee,truth,held,oo['models'],cfg,oo['held_out_counts'])
                        fit_count+=independent.verify_predictions(ee,truth,fit,oo['models'],cfg,oo['fitting_counts'])
                        assert independent.metric(np.asarray(ii['inner_counts']).sum(0))['f1']==ii['inner_f1']
                        assert independent.metric(np.asarray(oo['held_out_counts']).sum(0))==oo['held_out'] and independent.metric(np.asarray(oo['fitting_counts']).sum(0))==oo['fitting']
                    assert fold['original_counts']==origin['held_out_counts']==fold['candidates'][0]['held_out_counts'];origin_count+=len(held)
                    print(dict(seed=seed,partition=fs,fold=fold['fold'],independent_held_masks=held_count),flush=True)
                assert sorted(seen)==list(range(350))
    adoption=summary['first_gate_passed']
    if adoption:
        extra=new.v2.read(new.OUT/'replication_summary.json');assert extra['rows']==independent_rows(new.INNER_REPLICATION) and extra['gate_passed']==independent.independent_gate(extra['rows']);adoption=extra['gate_passed']
    assert encoder_hash==new.base.controls.weights_sha(encoder.state_dict()) and all(q.grad is None for q in encoder.parameters())
    assert new.prepare()==p
    r=dict(passed=True,adopt_candidate=adoption,official_test_loaded=False,official_test_evaluation_rounds=5,rows=summary['rows'],training_audit=training_audit,
        input_protocol_sha256=digest,source_sha256=p['source_sha256'],frozen_encoder_verified=True,sample_replay_max_error=replay_error,
        independent_score_formula_max_error=formula_error,fresh_score_max_error=fresh_error,normal_scalars_recomputed=2,components_recomputed=components_count,
        independent_held_masks_verified=held_count,independent_inner_masks_verified=inner_count,independent_fit_masks_verified=fit_count,original_masks_verified=origin_count,
        original_control_exact=True,independent_summary_and_bootstrap_verified=True,inference_label_independence_verified=True,limitations=p['limitations'])
    new.hw2.write_json(new.OUT/'verification.json',r);print(json.dumps(r),flush=True)
if __name__=='__main__':
    with threadpool_limits(2):main()

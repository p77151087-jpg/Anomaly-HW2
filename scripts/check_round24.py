"""Audit fixed epochs, SSIM scores, masks, isolation and the primary adoption gate."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import ssim_v24 as new
import bottleneck_hw2 as diag
from qa.preflight_ssim24 import independent
YY,XX=np.mgrid[:512,:512]
def dense(shapes):
    mask=np.zeros((512,512),bool)
    for s in shapes:
        dy=YY-s['center'][0];dx=XX-s['center'][1];v=np.asarray(s['vectors']);a=np.asarray(s['axes'])
        u=(dy*v[0,0]+dx*v[1,0])/a[0];w=(dy*v[0,1]+dx*v[1,1])/a[1];mask|=(u*u+w*w)<=1.
    return mask
def direct(mask,t):return np.array([np.count_nonzero(mask&t),np.count_nonzero(mask&~t),np.count_nonzero(~mask&t),np.count_nonzero(~mask&~t)],np.int64)
def verify_predictions(entries,truth,indices,specs,cfg,saved):
    models=new.restore_models(specs);measured=[]
    for i in indices:
        clean={'components':entries[i]['components']};mask=dense(diag.shapes(clean,models,cfg))
        assert np.array_equal(mask,new.multi.predict(clean,models,cfg))
        if i%70==0:
            poison=dict(clean,label_geometry={'axes':[999,999],'center':[-999,-999]},defective=not entries[i]['defective'],diagnostic_nearest_component=-1)
            assert np.array_equal(mask,new.multi.predict(poison,models,cfg))
        measured.append(direct(mask,truth[i]))
    assert np.array_equal(measured,saved)
    return len(indices)
@torch.inference_mode()
def training_check(seed,train,normal,images,device):
    d=new.directory('ssim',seed);r=new.v2.read(d/'training_result.json');h=new.v2.read(d/'history.json');control=new.v2.read(new.directory('mse',seed)/'training_result.json')
    assert r['source_sha256']==new.sha(new.ROOT/'ssim_v24.py') and r['input_protocol_sha256']==new.sha(new.OUT/'input_protocol.json')
    assert r['history_sha256']==new.sha(d/'history.json') and r['checkpoint_sha256']==new.sha(d/'last.pt')
    assert r['training_images']==new.prepare()['training_images'] and r['selected_epoch']==20 and r['parameters']==518129
    assert [x['epoch'] for x in h]==list(range(1,21))
    old=new.v2.read(new.directory('mse',seed)/'history.json');assert [x['minibatch_order_sha256'] for x in h]==[x['minibatch_order_sha256'] for x in old]
    new.hw2.seed_everything(seed);model=new.controls.DropoutAutoencoder(0.).to(device)
    assert new.controls.weights_sha(model.state_dict())==r['initial_weights_sha256']==control['initial_weights_sha256']
    state=torch.load(d/'last.pt',map_location='cpu',weights_only=True);assert state['epoch']==20 and state['loss_weight']==.1 and state['seed']==seed
    model.load_state_dict(state['state_dict']);model.eval()
    fit=new.hw2.reconstruction_metrics(model,train,device);held=new.hw2.reconstruction_metrics(model,normal,device)
    for actual,saved in [(fit,r['clean_eval_training']),(held,r['clean_eval_validation_normal'])]:
        for k in actual:assert np.isclose(actual[k],saved[k],rtol=1e-6,atol=1e-10)
    assert np.isclose((held['mse']-fit['mse'])/fit['mse'],r['eval_normal_mse_gap_ratio'],atol=1e-7)
    signed=np.load(new.cache_dir('ssim',seed)/'signed.npy',mmap_mode='r');maximum=0.
    for start in range(0,350,4):
        x=torch.from_numpy(np.array(images[start:start+4,None])).to(device);fresh=(model(x)-x)[:,0].cpu().numpy();maximum=max(maximum,float(np.max(np.abs(fresh-signed[start:start+len(x)]))))
    assert maximum<1e-4;del model;torch.cuda.empty_cache()
    return dict(seed=seed,normal_mse_gap_ratio=r['eval_normal_mse_gap_ratio'],fresh_residual_max_error=maximum,epochs_verified=20,minibatch_orders_verified=20)
def main():
    new.guard();p=new.prepare();pre=new.v2.read(new.OUT/'preflight.json');assert pre['passed'] and pre['input_protocol_sha256']==new.sha(new.OUT/'input_protocol.json')
    splits=new.v2.read(new.hw2.RESULTS/'splits.json');training,_=new.hw2.load_arrays(splits['train_normal'],512,masks=False)
    images=np.load(new.v2.CACHE/'images.npy',mmap_mode='r');truth=np.load(new.v2.CACHE/'truth.npy',mmap_mode='r');normal=images[:200,None]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');trained=[training_check(s,training,normal,images,device) for s in new.SEEDS];del training
    aa,bb=[np.load(new.v2.CACHE/f'denoise_seed{s}.npy',mmap_mode='r') for s in new.SEEDS]
    ni=np.load(new.NORMAL_SOURCE/'normal_images.npy',mmap_mode='r');nr=np.load(new.NORMAL_SOURCE/'normal_residuals.npy',mmap_mode='r')
    maps_checked=0;scale_checked=0;components_checked=0;max_math_error=0.
    entries_by_seed={};labels=np.array([x['defective'] for x in new.v2.read(new.ORIGINAL/'validation_components.json')])
    for seed in new.SEEDS:
        entries_by_seed[seed]=[new.v2.read(new.OUT/f'components_{seed}_{j}.json') for j in range(4)]
        for loss in ['mse','ssim']:
            target=new.CACHE/f'{loss}_seed{seed}';meta=new.v2.read(target/'score_cache.json')
            assert meta==new.v2.read(new.OUT/f'score_{loss}_{seed}.json') and not meta['official_test_loaded'] and meta['normal_calibration_images']==p['normal_calibration_images']
            for n,h in meta['cache_sha256'].items():assert new.sha(target/n)==h
            compact=np.load(new.cache_dir(loss,seed)/'signed.npy',mmap_mode='r');sn=np.load(target/'normal_signed.npy',mmap_mode='r')
            ns=np.load(target/'normal_dssim.npy',mmap_mode='r');vs=np.load(target/'validation_dssim.npy',mmap_mode='r')
            qb=[];qs=[]
            for i in range(128):qb.extend(new.base_score([sn[i],nr[1,i],nr[2,i]])[8:-8:4,8:-8:4].ravel());qs.extend(ns[i,8:-8:4,8:-8:4].ravel())
            assert float(np.quantile(qb,.999)/np.quantile(qs,.999))==meta['normalizer'];scale_checked+=1
            for group,x,res,indices,saved in [('normal',ni,[sn,nr[1],nr[2]],[0,127],ns),('validation',images,[compact,aa,bb],[0,199,200,349],vs)]:
                for i in indices:
                    expected=sum(independent(x[i],x[i]+r[i]) for r in res)/3
                    error=float(np.max(np.abs(expected-saved[i])));assert error<2e-4;max_math_error=max(max_math_error,error);maps_checked+=1
            for arm in new.ARMS:
                if arm['loss']!=loss:continue
                entries=entries_by_seed[seed][arm['index']]
                for i,e in enumerate(entries):
                    actual=new.components(new.fused([compact[i],aa[i],bb[i]],vs[i],meta['normalizer'],arm['score_weight']),(aa[i]+bb[i])/2)
                    assert actual==e['components'];components_checked+=1
            del qb,qs
        assert entries_by_seed[seed][0]==new.v2.read(new.directory('mse',seed)/'validation_components.json')
    original=new.v2.read(new.ORIGINAL/'validation_components.json');cfg=p['geometry_config'];held_verified=0;fit_verified=0;inner_verified=0;original_verified=0
    summary=new.v2.read(new.OUT/'summary.json');assert summary['rows']==new.summaries() and summary['first_gate_passed']==new.gate(summary['rows'])
    inner_seeds=[new.INNER]+([24420] if summary['first_gate_passed'] else [])
    for inner in inner_seeds:
        for seed in new.SEEDS:
            entries=entries_by_seed[seed]
            for fs in new.FOLDS:
                report=new.v2.read(new.OUT/f'validation_{seed}_{fs}_{inner}.json');assert not report['official_test_loaded'] and report['input_protocol_sha256']==new.sha(new.OUT/'input_protocol.json')
                folds=list(StratifiedKFold(5,shuffle=True,random_state=fs).split(original,labels));seen=[]
                old=new.v2.read(new.directory('mse',seed)/f'validation_{fs}.json');old_original=new.v2.read(new.ORIGINAL/f'validation_{fs}.json')
                for f,(fit,held),matched,origin in zip(report['folds'],folds,old['folds'],old_original['folds']):
                    a,b=train_test_split(fit,test_size=.25,stratify=labels[fit],random_state=inner+f['fold'])
                    assert f['fitting_indices']==fit.tolist() and f['held_out_indices']==held.tolist() and f['inner_fitting_indices']==a.tolist() and f['inner_validation_indices']==b.tolist()
                    assert set(a).isdisjoint(b) and set(a)|set(b)==set(fit) and set(fit).isdisjoint(held);seen.extend(held.tolist())
                    assert f['selected_index']==max(f['inner_history'],key=lambda x:x['inner_f1'])['candidate_index']
                    for j in range(4):
                        h=f['inner_history'][j];outer=f['candidates'][j];assert h['candidate_index']==outer['candidate_index']==j
                        assert new.export_models(new.fit_models(entries[j],a,cfg))==h['models']
                        assert new.export_models(new.fit_models(entries[j],fit,cfg))==outer['models']
                        inner_verified+=verify_predictions(entries[j],truth,b,h['models'],cfg,h['inner_counts'])
                        held_verified+=verify_predictions(entries[j],truth,held,outer['models'],cfg,outer['held_out_counts'])
                        fit_verified+=verify_predictions(entries[j],truth,fit,outer['models'],cfg,outer['fitting_counts'])
                        for key,counts_key in [('held_out','held_out_counts'),('fitting','fitting_counts')]:assert new.hw2.confusion_metrics(*np.asarray(outer[counts_key]).sum(0))==outer[key]
                        assert new.hw2.confusion_metrics(*np.asarray(h['inner_counts']).sum(0))['f1']==h['inner_f1']
                    assert f['candidates'][0]['held_out_counts']==matched['held_out_counts']
                    assert f['original_counts']==origin['held_out_counts']
                    original_verified+=verify_predictions(original,truth,held,f['original_models'],cfg,f['original_counts'])
                    print(dict(training_seed=seed,fold_seed=fs,fold=f['fold'],independent_held_masks=held_verified),flush=True)
                assert sorted(seen)==list(range(350))
    adoption=summary['first_gate_passed']
    if adoption:
        extra=new.v2.read(new.OUT/'replication_summary.json');assert extra['rows']==new.summaries(24420) and extra['gate_passed']==new.gate(extra['rows']);adoption=extra['gate_passed']
    r=dict(passed=True,adopt_candidate=adoption,official_test_loaded=False,official_test_evaluation_rounds=5,rows=summary['rows'],
        input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),source_sha256=p['source_sha256'],training_audit=trained,
        components_recomputed=components_checked,independent_held_masks_verified=held_verified,independent_fit_masks_verified=fit_verified,
        independent_inner_masks_verified=inner_verified,original_masks_verified=original_verified,matched_controls_exact=True,
        independent_dssim_maps_verified=maps_checked,maximum_independent_dssim_error=max_math_error,normal_scalars_recomputed=scale_checked,
        inference_label_independence_verified=True,limitations=p['limitations'])
    new.hw2.write_json(new.OUT/'verification.json',r);print(json.dumps(r),flush=True)
if __name__=='__main__':
    with threadpool_limits(2):main()

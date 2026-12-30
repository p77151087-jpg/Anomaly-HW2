"""Independent gradient diagnostics, provenance and dense-mask nested audit."""
from pathlib import Path
import hashlib,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import gradient_v32 as new
from scripts import check_round25 as audit
from qa.preflight_gradient32 import independent_numpy


@torch.no_grad()
def independent_diagnostics(model,images):
    device=next(model.parameters()).device;model.eval();square=absolute=0.;pixels=0;gradient=0.;number=0
    for start in range(0,len(images),4):
        x=torch.from_numpy(np.array(images[start:start+4])).to(device);e=(model(x)-x).cpu().numpy().astype(np.float64)
        square+=np.square(e).sum();absolute+=np.abs(e).sum();pixels+=e.size
        gradient+=independent_numpy(e)*len(x);number+=len(x)
    return dict(mse=float(square/pixels),mae=float(absolute/pixels),gradient_loss=float(gradient/number),images=number)


def close_dict(a,b,rtol=3e-6):
    assert set(a)==set(b)
    for k in a:assert np.isclose(a[k],b[k],rtol=rtol,atol=1e-12),(k,a[k],b[k])


def independent_rows(inner):
    rows=[]
    for seed in new.SEEDS:
        training=[new.v2.read(new.directory(j,seed)/'training_result.json') for j in range(3)]
        diagnostics=[new.v2.read(new.OUT/f'control_diagnostics_{seed}.json')]+[dict(training=training[j]['diagnostics'],held=training[j]['held_gradient_diagnostics']) for j in [1,2]]
        for fs in new.FOLDS:
            report=new.v2.read(new.OUT/f'validation_{seed}_{fs}_{inner}.json');original=np.zeros((350,4),np.int64);matched=np.zeros_like(original)
            for f in report['folds']:original[f['held_out_indices']]=f['original_counts'];matched[f['held_out_indices']]=f['candidates'][0]['held_out_counts']
            for arm in ['primary',0,1,2]:
                c=np.zeros_like(original);gaps=[];selected=[]
                for f in report['folds']:
                    j=f['selected_index'] if arm=='primary' else arm;q=f['candidates'][j];c[f['held_out_indices']]=q['held_out_counts'];selected.append(j)
                    gaps.append(audit.metric(np.asarray(q['fitting_counts']).sum(0))['f1']-audit.metric(np.asarray(q['held_out_counts']).sum(0))['f1'])
                m=audit.metric(c.sum(0));of=audit.metric(original.sum(0))['f1'];mf=audit.metric(matched.sum(0))['f1']
                rows.append(dict(arm=str(arm),training_seed=seed,fold_seed=fs,inner_seed=inner,held_out=m,matched_control_f1=mf,original_f1=of,
                    difference_matched=m['f1']-mf,difference_original=m['f1']-of,paired_matched_95=audit.bootstrap(matched,c),paired_original_95=audit.bootstrap(original,c),maximum_fit_minus_held=max(gaps),selected_indices=selected,
                    normal_false_images=int(np.sum(c[:200,1]>0)),matched_normal_false_images=int(np.sum(matched[:200,1]>0)),original_normal_false_images=int(np.sum(original[:200,1]>0)),
                    neural_normal_mse_gap_ratio=max(training[j]['eval_normal_mse_gap_ratio'] for j in selected),
                    neural_normal_gradient_gap_ratio=max(diagnostics[j]['held']['gradient_loss']/diagnostics[j]['training']['gradient_loss']-1 for j in selected)))
    return rows


def independent_gate(rows):
    primary=[r for r in rows if r['arm']=='primary'];assert len(primary)==4
    return all(r['difference_matched']>.003 and r['difference_original']>.003 and r['paired_matched_95'][0]>0 and r['paired_original_95'][0]>0
        and r['maximum_fit_minus_held']<.10 and r['neural_normal_mse_gap_ratio']<.10 and r['normal_false_images']<=min(r['matched_normal_false_images'],r['original_normal_false_images'])
        and r['neural_normal_gradient_gap_ratio']<.10 for r in primary)


def main():
    new.guard();new.precision();p=new.prepare();digest=new.sha(new.OUT/'input_protocol.json');pre=new.v2.read(new.OUT/'preflight.json');assert pre['passed'] and pre['input_protocol_sha256']==digest
    splits=new.v2.read(new.hw2.RESULTS/'splits.json');training,_=new.hw2.load_arrays(splits['train_normal'],512,masks=False)
    images=np.load(new.v2.CACHE/'images.npy',mmap_mode='r');truth=np.load(new.v2.CACHE/'truth.npy',mmap_mode='r');normal=images[:200,None]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Recompute coefficient calibration from fitting-only32 normals with NumPy Sobel arithmetic.
    model=new.controls.DropoutAutoencoder(0.).to(device);ref=new.directory(0,42)/'last.pt'
    model.load_state_dict(torch.load(ref,map_location='cpu',weights_only=True)['state_dict'])
    calibration=new.v2.read(new.OUT/'calibration.json');measured=independent_diagnostics(model,training[:32])
    close_dict({k:measured[k] for k in calibration['reference']},calibration['reference'])
    assert calibration['images']==p['training_images'][:32] and calibration['checkpoint_sha256']==new.sha(ref)
    assert calibration['lambdas']==p['lambdas']
    assert np.allclose(calibration['lambdas'],[a['reference_fraction']*measured['mse']/measured['gradient_loss'] for a in new.ARMS],rtol=3e-6,atol=0)
    training_audit=[];maximum_residual_error=0.
    old_protocol=new.v2.read(new.RETAINED/'input_protocol.json')
    for seed in new.SEEDS:
        for arm in range(3):
            d=new.directory(arm,seed);result=new.v2.read(d/'training_result.json');h=new.v2.read(d/'history.json');state=torch.load(d/'last.pt',map_location='cpu',weights_only=True)
            assert result['checkpoint_sha256']==new.sha(d/'last.pt') and result['history_sha256']==new.sha(d/'history.json')
            if arm==0:
                assert result['source_sha256']==new.sha(new.ROOT/'contractive_v30.py')==old_protocol['source_sha256']['contractive_v30.py']
                assert result['input_protocol_sha256']==new.sha(new.RETAINED/'input_protocol.json') and state['settings']==old_protocol['settings']
            else:
                assert result['source_sha256']==new.sha(new.ROOT/'gradient_v32.py') and result['input_protocol_sha256']==digest and state['settings']==p['settings']
            assert result['selected_epoch']==state['epoch']==20 and len(h)==20 and state['lambda_value']==result['lambda_value']==p['lambdas'][arm]
            new.hw2.seed_everything(seed);model=new.controls.DropoutAutoencoder(0.).to(device)
            initial=new.controls.weights_sha(model.state_dict());assert initial==result['initial_weights_sha256']==state['initial_weights_sha256']==new.v2.read(new.directory(0,seed)/'training_result.json')['initial_weights_sha256']
            assert result['parameters']==sum(q.numel() for q in model.parameters())==518129
            order=torch.Generator().manual_seed(seed);reference_history=new.v2.read(new.directory(0,seed)/'history.json')
            for epoch,row in enumerate(h,1):
                ix=torch.randperm(800,generator=order).numpy();assert row['epoch']==epoch and row['minibatch_order_sha256']==hashlib.sha256(ix.tobytes()).hexdigest()==reference_history[epoch-1]['minibatch_order_sha256']
                value=row['training_gradient_term'] if arm else row['training_jacobian_term']
                assert np.isfinite([row['training_objective'],row['training_mse_term'],value]).all() and value>=0
                assert abs(row['training_objective']-row['training_mse_term']-p['lambdas'][arm]*value)<1e-7
            model.load_state_dict(state['state_dict']);model.eval();fit=independent_diagnostics(model,training);held=independent_diagnostics(model,normal)
            close_dict({k:fit[k] for k in ['mse','mae']},result['clean_eval_training']);close_dict({k:held[k] for k in ['mse','mae']},result['clean_eval_validation_normal'])
            assert np.isclose(result['eval_normal_mse_gap_ratio'],result['clean_eval_validation_normal']['mse']/result['clean_eval_training']['mse']-1,atol=1e-12)
            if arm==0:
                saved=new.v2.read(new.OUT/f'control_diagnostics_{seed}.json');assert saved['checkpoint_sha256']==result['checkpoint_sha256'] and saved['input_protocol_sha256']==digest
                expected_fit,expected_held=saved['training'],saved['held']
            else:expected_fit,expected_held=result['diagnostics'],result['held_gradient_diagnostics']
            close_dict({k:fit[k] for k in expected_fit},expected_fit);close_dict({k:held[k] for k in expected_held},expected_held)
            residual=np.load(new.cache_dir(arm,seed)/'signed.npy',mmap_mode='r');meta=new.v2.read(d/'residual_cache.json');assert meta['checkpoint_sha256']==result['checkpoint_sha256'] and meta['signed_sha256']==new.sha(new.cache_dir(arm,seed)/'signed.npy')
            with torch.no_grad():
                for start in range(0,350,4):
                    x=torch.from_numpy(np.array(images[start:start+4,None])).to(device);fresh=(model(x)-x)[:,0].cpu().numpy();maximum_residual_error=max(maximum_residual_error,float(np.max(np.abs(fresh-residual[start:start+len(x)]))))
            training_audit.append(dict(seed=seed,arm=arm,epochs_verified=20,initialization_and_order_matched=True,normal_metrics_recomputed=True,multiscale_gradient_diagnostics_recomputed=True,retained_control=(arm==0)));print(dict(training_audit=d.name),flush=True)
    assert maximum_residual_error<1e-5;del training;torch.cuda.empty_cache()
    original=new.v2.read(new.ORIGINAL/'validation_components.json');labels=np.array([e['defective'] for e in original]);assert labels.tolist()==[False]*200+[True]*150
    aa,bb=[np.load(new.v2.CACHE/f'denoise_seed{s}.npy',mmap_mode='r') for s in new.SEEDS];entries={};component_count=0
    for seed in new.SEEDS:
        entries[seed]=[new.v2.read(new.OUT/f'components_{seed}_{j}.json') for j in range(3)]
        for j in range(3):
            residual=np.load(new.cache_dir(j,seed)/'signed.npy',mmap_mode='r')
            for i,e in enumerate(entries[seed][j]):
                assert e['image']==original[i]['image'] and e['defective']==original[i]['defective'] and e.get('label_geometry')==original[i].get('label_geometry')
                assert new.components(new.base_score([residual[i],aa[i],bb[i]]),(aa[i]+bb[i])/2)==e['components'];component_count+=1
    summary=new.v2.read(new.OUT/'summary.json');assert summary['rows']==independent_rows(new.INNER) and summary['first_gate_passed']==independent_gate(summary['rows'])
    held_count=inner_count=fit_count=original_count=0
    for inner in [new.INNER]+([new.INNER_REPLICATION] if summary['first_gate_passed'] else []):
        for seed in new.SEEDS:
            for fs in new.FOLDS:
                report=new.v2.read(new.OUT/f'validation_{seed}_{fs}_{inner}.json');assert report['input_protocol_sha256']==digest and not report['official_test_loaded']
                old=new.v2.read(new.ORIGINAL/f'validation_{fs}.json');retained=new.v2.read(new.RETAINED/f'validation_{seed}_{fs}_3020.json');seen=[];cfg=p['geometry_config']
                for f,(fit,held),origin in zip(report['folds'],StratifiedKFold(5,shuffle=True,random_state=fs).split(original,labels),old['folds']):
                    a,b=train_test_split(fit,test_size=.25,stratify=labels[fit],random_state=inner+f['fold'])
                    assert f['fitting_indices']==fit.tolist() and f['held_out_indices']==held.tolist() and f['inner_fitting_indices']==a.tolist() and f['inner_validation_indices']==b.tolist()
                    assert set(a).isdisjoint(b) and set(fit).isdisjoint(held);seen.extend(held.tolist())
                    assert f['selected_index']==max(range(3),key=lambda j:audit.metric(np.asarray(f['inner_history'][j]['inner_counts']).sum(0))['f1'])
                    for j in range(3):
                        ee=entries[seed][j];ii=f['inner_history'][j];oo=f['candidates'][j]
                        assert new.export_models(new.fit_models(ee,a,cfg))==ii['models'] and new.export_models(new.fit_models(ee,fit,cfg))==oo['models']
                        inner_count+=audit.verify_predictions(ee,truth,b,ii['models'],cfg,ii['inner_counts']);held_count+=audit.verify_predictions(ee,truth,held,oo['models'],cfg,oo['held_out_counts']);fit_count+=audit.verify_predictions(ee,truth,fit,oo['models'],cfg,oo['fitting_counts'])
                        assert audit.metric(np.asarray(ii['inner_counts']).sum(0))['f1']==ii['inner_f1'] and audit.metric(np.asarray(oo['held_out_counts']).sum(0))==oo['held_out'] and audit.metric(np.asarray(oo['fitting_counts']).sum(0))==oo['fitting']
                    assert f['candidates'][0]['held_out_counts']==retained['folds'][f['fold']]['candidates'][0]['held_out_counts']
                    assert f['original_counts']==origin['held_out_counts'];original_count+=audit.verify_predictions(original,truth,held,f['original_models'],cfg,f['original_counts'])
                    print(dict(seed=seed,partition=fs,fold=f['fold'],independent_held_masks=held_count),flush=True)
                assert sorted(seen)==list(range(350))
    adopted=summary['first_gate_passed']
    if adopted:
        extra=new.v2.read(new.OUT/'replication_summary.json');assert extra['rows']==independent_rows(new.INNER_REPLICATION) and extra['gate_passed']==independent_gate(extra['rows']);adopted=extra['gate_passed']
    assert new.prepare()==p
    proof=dict(passed=True,adopt_candidate=adopted,official_test_loaded=False,official_test_evaluation_rounds=5,neural_training=True,input_protocol_sha256=digest,source_sha256=p['source_sha256'],rows=summary['rows'],training_audit=training_audit,
        independent_sobel_and_parameter_gradient_preflight_verified=True,calibration_recomputed_from_fitting_normals=True,all_clean_normal_and_gradient_metrics_recomputed=True,new_neural_models=4,retained_controls=2,
        fresh_residual_max_error=maximum_residual_error,components_recomputed=component_count,independent_held_masks_verified=held_count,independent_inner_masks_verified=inner_count,independent_fit_masks_verified=fit_count,original_masks_verified=original_count,
        independent_summary_bootstrap_and_gate_verified=True,inference_label_independence_verified=True,limitations=p['limitations'])
    new.hw2.write_json(new.OUT/'verification.json',proof);print(json.dumps({k:v for k,v in proof.items() if k not in ['rows','limitations','source_sha256']}),flush=True)


if __name__=='__main__':
    with threadpool_limits(2):main()

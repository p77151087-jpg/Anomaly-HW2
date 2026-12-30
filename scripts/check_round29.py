"""Independent NumPy weighted kernel solves, crossfit groups and dense masks."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.model_selection import KFold,StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import robust_geometry_v29 as new
from scripts import check_round25 as independent

def kernel_model(x,y,cfg,w=None):
    mean=x.mean(0);scale=x.std(0);scale[scale<np.finfo(float).eps]=1.;z=(x-mean)/scale
    square=np.maximum(np.sum(z*z,axis=1)[:,None]+np.sum(z*z,axis=1)[None]-2*z@z.T,0);gamma=cfg['gamma_factor']/x.shape[1];k=np.exp(-gamma*square)
    weight=np.ones(len(x)) if w is None else w;root=np.sqrt(weight);coef=root[:,None]*np.linalg.solve(root[:,None]*k*root[None,:]+cfg['alpha']*np.eye(len(x)),root[:,None]*y)
    def predict(q):
        zz=(q-mean)/scale;dist=np.maximum(np.sum(zz*zz,axis=1)[:,None]+np.sum(z*z,axis=1)[None]-2*zz@z.T,0)
        return np.exp(-gamma*dist)@coef
    return predict,mean,scale,z,coef

def independent_rows(inner):
    result=[]
    for seed in new.SEEDS:
        for fs in new.FOLDS:
            report=new.v2.read(new.OUT/f'validation_{seed}_{fs}_{inner}.json');original=np.zeros((350,4),np.int64)
            for f in report['folds']:original[f['held_out_indices']]=f['original_counts']
            of=independent.metric(original.sum(0))['f1'];miness=min(min(f[b]['effective_sample_fractions']) for f in report['folds'] for b in ['inner_bundle','outer_bundle'])
            for arm in ['primary',0,1,2]:
                c=np.zeros_like(original);gaps=[];selected=[]
                for f in report['folds']:
                    j=f['selected_index'] if arm=='primary' else arm;v=f['candidates'][j];c[f['held_out_indices']]=v['held_out_counts'];selected.append(j)
                    gaps.append(independent.metric(np.asarray(v['fitting_counts']).sum(0))['f1']-independent.metric(np.asarray(v['held_out_counts']).sum(0))['f1'])
                metric=independent.metric(c.sum(0));result.append(dict(arm=str(arm),calibration_seed=seed,fold_seed=fs,inner_seed=inner,held_out=metric,original_f1=of,difference_original=metric['f1']-of,
                    paired_original_95=independent.bootstrap(original,c),maximum_fit_minus_held=max(gaps),selected_indices=selected,minimum_effective_sample_fraction=miness,
                    normal_false_images=int(np.sum(c[:200,1]>0)),original_normal_false_images=int(np.sum(original[:200,1]>0))))
    return result

def independent_gate(rows):
    primary=[r for r in rows if r['arm']=='primary'];assert len(primary)==4
    return all(r['difference_original']>.003 and r['paired_original_95'][0]>0 and r['maximum_fit_minus_held']<.10 and r['minimum_effective_sample_fraction']>=.5 and r['normal_false_images']<=r['original_normal_false_images'] for r in primary)

def verify_bundle(entries,indices,bundle,cfg,seed):
    ids=[];xx=[];yy=[]
    for i in indices:
        entry=entries[int(i)];j=entry.get('diagnostic_nearest_component')
        if j is None:continue
        c=entry['components'][j]
        if np.linalg.norm(np.asarray(c['center'])-entry['label_geometry']['center'])>10:continue
        ids.append(int(i));xx.append(new.multi.inputs(c,'ratio_kernel'));yy.append(np.asarray(entry['label_geometry']['axes'])/max(c['axes'][1],1.))
    ids=np.array(ids);x=np.asarray(xx,np.float64);y=np.asarray(yy,np.float64);assert bundle['fitting_indices']==list(map(int,indices)) and bundle['matched_indices']==ids.tolist() and bundle['calibration_seed']==seed
    assert hashlib.sha256(ids.tobytes()+x.tobytes()+y.tobytes()).hexdigest()==bundle['fitting_rows_sha256']
    out=np.zeros_like(y);seen=[]
    for (a,b),group in zip(KFold(3,shuffle=True,random_state=seed).split(ids),bundle['crossfit_groups']):
        assert group['fitting_indices']==ids[a].tolist() and group['held_out_indices']==ids[b].tolist() and set(ids[a]).isdisjoint(ids[b]);seen.extend(ids[b].tolist())
        out[b]=kernel_model(x[a],y[a],cfg)[0](x[b])
    assert sorted(seen)==sorted(ids.tolist());oof_error=float(np.max(np.abs(out-bundle['crossfit_predictions'])));assert oof_error<2e-7
    residual=out-y;center=np.median(residual,axis=0);scale=np.maximum(1.4826*np.median(np.abs(residual-center),axis=0),.01)
    raw=np.clip(1/(1+np.mean(((residual-center)/scale)**2,axis=1)),.1,1)
    assert np.allclose(center,bundle['crossfit_residual_center'],atol=2e-7) and np.allclose(scale,bundle['crossfit_residual_scale'],atol=2e-7)
    assert np.allclose(raw,bundle['raw_weights'],atol=2e-6) and np.isclose(np.mean((out-y)**2),bundle['baseline_crossfit_axis_mse'],rtol=1e-6,atol=1e-9)
    original=new.base.export_models(new.base.fit_models(entries,indices,cfg));assert new.specs_for(bundle,0)==original
    maximum=0.
    queries=np.asarray([new.multi.inputs(c,'ratio_kernel') for e in entries for c in e['components']])
    for j,strength in enumerate([0.,.5,1.]):
        # Saved OOF values give a second exact-input formula check separate from
        # the independently solved OOF prediction check above.
        saved_r=np.asarray(bundle['crossfit_predictions'])-y;sc=np.median(saved_r,axis=0);ss=np.maximum(1.4826*np.median(np.abs(saved_r-sc),axis=0),.01)
        expected_raw=np.clip(1/(1+np.mean(((saved_r-sc)/ss)**2,axis=1)),.1,1);w=(1-strength)+strength*expected_raw;w/=w.mean()
        assert np.array_equal(w,np.asarray(bundle['normalized_weights'][j])) and np.isclose(w.mean(),1)
        ess=float(w.sum()**2/np.square(w).sum()/len(w));assert ess==bundle['effective_sample_fractions'][j]
        predict,mean,std,z,coef=kernel_model(x,y,cfg,w);spec=bundle['regressors'][j]
        assert np.allclose(mean,spec['mean']) and np.allclose(std,spec['scale']) and np.allclose(z,spec['kernel_x']) and np.isclose(spec['gamma'],.25/8)
        assert np.allclose(coef,spec['dual'],atol=2e-7,rtol=2e-6)
        measured=predict(queries);saved=new.v4.FrozenEstimator(spec).predict(queries);maximum=max(maximum,float(np.max(np.abs(measured-saved))))
        assert np.isclose(np.mean((predict(x)-y)**2),bundle['axis_fitting_mse'][j],rtol=2e-6,atol=1e-9)
        assert new.specs_for(bundle,j)[1:]==original[1:]
    assert maximum<2e-7
    return dict(rows=len(ids),oof_error=oof_error,weighted_prediction_error=maximum)

def main():
    new.guard();p=new.prepare();digest=new.sha(new.OUT/'input_protocol.json');pre=new.v2.read(new.OUT/'preflight.json');assert pre['passed'] and pre['input_protocol_sha256']==digest
    entries,truth=new.load();labels=np.array([e['defective'] for e in entries]);assert labels.tolist()==[False]*200+[True]*150
    summary=new.v2.read(new.OUT/'summary.json');assert summary['rows']==independent_rows(new.INNER) and summary['first_gate_passed']==independent_gate(summary['rows'])
    cfg=p['geometry_config'];held_count=inner_count=fit_count=original_count=bundles=axis_rows=0;max_oof=max_weighted=0.
    inners=[new.INNER]+([new.INNER_REPLICATION] if summary['first_gate_passed'] else [])
    for inner in inners:
        for seed in new.SEEDS:
            for fs in new.FOLDS:
                report=new.v2.read(new.OUT/f'validation_{seed}_{fs}_{inner}.json');old=new.v2.read(new.ORIGINAL/f'validation_{fs}.json');assert report['input_protocol_sha256']==digest and not report['official_test_loaded'];seen=[]
                for f,(fit,held),control in zip(report['folds'],StratifiedKFold(5,shuffle=True,random_state=fs).split(entries,labels),old['folds']):
                    a,b=train_test_split(fit,test_size=.25,stratify=labels[fit],random_state=inner+f['fold'])
                    assert f['fitting_indices']==fit.tolist() and f['held_out_indices']==held.tolist() and f['inner_fitting_indices']==a.tolist() and f['inner_validation_indices']==b.tolist()
                    assert set(a).isdisjoint(b) and set(fit).isdisjoint(held);seen.extend(held.tolist())
                    for indices,key in [(a,'inner_bundle'),(fit,'outer_bundle')]:
                        audit=verify_bundle(entries,indices,f[key],cfg,seed);bundles+=1;axis_rows+=audit['rows'];max_oof=max(max_oof,audit['oof_error']);max_weighted=max(max_weighted,audit['weighted_prediction_error'])
                    assert f['selected_index']==max(f['inner_history'],key=lambda q:q['inner_f1'])['candidate_index']
                    for j in range(3):
                        ii=f['inner_history'][j];oo=f['candidates'][j]
                        inner_count+=independent.verify_predictions(entries,truth,b,new.specs_for(f['inner_bundle'],j),cfg,ii['inner_counts'])
                        held_count+=independent.verify_predictions(entries,truth,held,new.specs_for(f['outer_bundle'],j),cfg,oo['held_out_counts'])
                        fit_count+=independent.verify_predictions(entries,truth,fit,new.specs_for(f['outer_bundle'],j),cfg,oo['fitting_counts'])
                        assert independent.metric(np.asarray(ii['inner_counts']).sum(0))['f1']==ii['inner_f1'] and independent.metric(np.asarray(oo['held_out_counts']).sum(0))==oo['held_out'] and independent.metric(np.asarray(oo['fitting_counts']).sum(0))==oo['fitting']
                    assert f['original_counts']==f['candidates'][0]['held_out_counts']==control['held_out_counts'];original_count+=len(held)
                    print(dict(calibration_seed=seed,partition=fs,fold=f['fold'],independent_held_masks=held_count),flush=True)
                assert sorted(seen)==list(range(350))
    adopted=summary['first_gate_passed']
    if adopted:
        extra=new.v2.read(new.OUT/'replication_summary.json');assert extra['rows']==independent_rows(new.INNER_REPLICATION) and extra['gate_passed']==independent_gate(extra['rows']);adopted=extra['gate_passed']
    assert new.prepare()==p
    proof=dict(passed=True,adopt_candidate=adopted,official_test_loaded=False,official_test_evaluation_rounds=5,neural_training=False,input_protocol_sha256=digest,source_sha256=p['source_sha256'],rows=summary['rows'],
        bundles_verified=bundles,crossfit_prediction_rows_verified=axis_rows,independent_oof_prediction_max_error=max_oof,independent_weighted_prediction_max_error=max_weighted,
        independent_held_masks_verified=held_count,independent_inner_masks_verified=inner_count,independent_fit_masks_verified=fit_count,original_masks_verified=original_count,
        neural_checkpoints_unchanged=True,fixed_components_input_verified=True,classifier_pose_unchanged=True,independent_weight_formula_and_ess_verified=True,
        original_control_exact=True,independent_summary_bootstrap_verified=True,inference_label_independence_verified=True,limitations=p['limitations'])
    new.hw2.write_json(new.OUT/'verification.json',proof);print(json.dumps({k:v for k,v in proof.items() if k not in ['rows','limitations','source_sha256']}),flush=True)

if __name__=='__main__':
    with threadpool_limits(2):main()

"""Recompute selection, cross-fit targets and all restored joint-axis masks."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import axis_v22 as new
import numpy as np,joblib
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
from scripts.check_round21 import dense,direct,check_crossfit


def main():
    new.install_guard();p=new.prepare();entries,truth,arrays=new.previous.load();labels=np.array([e['defective'] for e in entries]);g=new.v2.read(new.OUT/'repeat_gate.json')
    for n,d in p['ae_checkpoint_sha256'].items():assert new.sha(new.hw2.RESULTS/n)==d
    parts=[2120]+([22120] if g['repeat_teacher_partition'] else []);verified=0;candidate_verified=0;hashes={};rows=[]
    for part in parts:
        for fs in new.FOLD_SEEDS:
            r=new.v2.read(new.OUT/f'teacher{part}/validation_{fs}.json');ref=new.v2.read(new.hw2.RESULTS/f'optimization_v13/baseline/validation_{fs}.json');assert len(r['folds'])==5
            for f,(fit,held),old in zip(r['folds'],StratifiedKFold(5,shuffle=True,random_state=fs).split(np.arange(350),labels),ref['folds']):
                assert fit.tolist()==f['fitting_indices']==old['fitting_indices'] and held.tolist()==f['held_out_indices']==old['held_out_indices']
                a,b=train_test_split(fit,test_size=.25,random_state=fs+f['fold'],stratify=labels[fit]);assert a.tolist()==f['inner_fitting_indices'] and b.tolist()==f['inner_validation_indices']
                check_crossfit(f['teacher_cross_fitting'],f['teacher_manifest'],fit);check_crossfit(f['inner_teacher_cross_fitting'],f['inner_teacher_manifest'],a)
                x,y,groups,manifest=new.crossfit_rows(entries,a,arrays,p['geometry_config'],part+f['fold']);assert new.rows_digest(x,y)==f['inner_training_rows_sha256']
                assert groups==f['inner_teacher_cross_fitting'] and manifest==f['inner_teacher_manifest']
                teacher=new.multi.fit(entries,a,p['geometry_config'])
                assert [z['config'] for z in f['inner_candidates']]==new.CONFIGS
                for z in f['inner_candidates']:
                    model=new.bundle(teacher,new.fit_corrector(x,y,z['config']),z['config'],p['geometry_config'])
                    c=new.counts(entries,truth,b,arrays,model);assert np.array_equal(c,z['counts']) and new.hw2.confusion_metrics(*c.sum(0))==z['metrics'];candidate_verified+=len(b)
                x,y,groups,manifest=new.crossfit_rows(entries,fit,arrays,p['geometry_config'],part+100+f['fold']);assert new.rows_digest(x,y)==f['training_rows_sha256']
                assert groups==f['teacher_cross_fitting'] and manifest==f['teacher_manifest'] and len(y)==f['correction_training_rows']
                for family,allowed in new.FAMILIES.items():
                    row=f['families'][family];selected=max((f['inner_candidates'][i] for i in allowed),key=lambda z:z['metrics']['f1'])['config'];assert selected==row['selected']
                    path=new.OUT/row['checkpoint'];assert new.sha(path)==row['checkpoint_sha256'];hashes[row['checkpoint']]=row['checkpoint_sha256'];model=joblib.load(path)
                    assert model['fitting_indices']==fit.tolist() and model['selected']==selected and model['source_sha256']==new.sha(ROOT/'axis_v22.py')
                    assert model['input_protocol_sha256']==new.sha(new.OUT/'input_protocol.json') and model['training_rows_sha256']==new.rows_digest(x,y)
                    baseline=dict(model,corrector=None,selected=new.CONFIGS[0]);hc=[];bc=[]
                    if selected['kind']=='boost':
                        for estimator in model['corrector'].estimators_:
                            assert estimator.max_depth==2 and estimator.min_samples_leaf>=20 and estimator.l2_regularization>=10 and estimator.early_stopping is False
                    for i in held:
                        e={'components':entries[i]['components']};shapes=new.predict_shapes(e,int(i),arrays,model);base=new.predict_shapes(e,int(i),arrays,baseline)
                        prediction=dense(shapes);assert np.array_equal(prediction,new.diag.render(shapes));hc.append(direct(prediction,truth[i]));bc.append(direct(dense(base),truth[i]))
                        assert len(shapes)==len(base)
                        for s,t in zip(shapes,base):
                            assert np.array_equal(s['center'],t['center']) and np.array_equal(s['vectors'],t['vectors'])
                            assert np.all(s['axes']/t['axes']>=.8-1e-10) and np.all(s['axes']/t['axes']<=1.25+1e-10)
                        poisoned=dict(e,label_geometry={'axes':[999.,999.],'center':[-999.,-999.]},defective=not entries[i]['defective'],diagnostic_nearest_component=-1)
                        assert np.array_equal(new.diag.render(new.predict_shapes(poisoned,int(i),arrays,model)),prediction)
                    assert np.array_equal(hc,row['held_out_counts']) and np.array_equal(bc,f['baseline_counts']) and np.array_equal(bc,old['held_out_counts'])
                    assert new.hw2.confusion_metrics(*np.sum(hc,0))==row['held_out']
                    assert np.array_equal(new.counts(entries,truth,fit,arrays,model),row['fitting_counts']);verified+=len(held)
                print(dict(audit_partition=part,fold_seed=fs,fold=f['fold'],verified=verified,candidate_verified=candidate_verified),flush=True)
        rows.extend(new.summarize(part))
    repeat,recomputed=new.gate(2120);assert repeat==g['repeat_teacher_partition'] and recomputed==g['rows']
    result=dict(passed=True,adopt_candidate=repeat and new.gate(22120)[0],experiments=rows,unique_validation_images=350,held_image_predictions_verified=verified,inner_candidate_image_predictions_verified=candidate_verified,
        checkpoints_sha256=hashes,independent_dense_masks=True,inference_label_independence_verified=True,crossfit_training_rows_recomputed=True,selection_recomputed=True,baseline_exactly_matches_frozen_reference=True,
        repeat_gate=g,source_sha256=p['source_sha256'],input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),official_test_loaded=False,limitations=p['limitations'])
    new.hw2.write_json(new.OUT/'verification.json',result);print(json.dumps(dict(passed=True,adopt=result['adopt_candidate'],models=len(hashes),held=verified,inner=candidate_verified)),flush=True)


if __name__=='__main__':
    with threadpool_limits(2):main()

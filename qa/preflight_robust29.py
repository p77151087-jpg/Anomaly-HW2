"""Pre-F1 reweighting, fitting-label isolation and unchanged geometry heads checks."""
from pathlib import Path
import sys,json,copy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import robust_geometry_v29 as new

def main():
    new.guard();p=new.prepare();entries,truth=new.load();cfg=p['geometry_config']
    labels=np.array([e['defective'] for e in entries]);fit,held=next(StratifiedKFold(5,shuffle=True,random_state=20261006).split(entries,labels));a,b=train_test_split(fit,test_size=.25,stratify=labels[fit],random_state=new.INNER)
    residual=np.array([[0.,0.],[0.,0.],[0.,0.],[100.,-100.]])
    center,scale,raw,weights,ess=new.weighting(residual)
    assert np.array_equal(center,[0.,0.]) and np.array_equal(scale,[.01,.01]) and raw[-1]==.1 and np.all(raw[:3]==1)
    assert all(np.isclose(w.mean(),1) for w in weights) and ess[0]==1
    assert all(np.array_equal(w,np.ones(4)) for w in new.weighting(np.zeros((4,2)))[3])
    bundle=new.fit_bundle(entries,a,cfg,42);baseline=new.base.export_models(new.base.fit_models(entries,a,cfg))
    assert new.specs_for(bundle,0)==baseline and all(new.specs_for(bundle,j)[1:]==baseline[1:] for j in range(3))
    seen=[]
    for group in bundle['crossfit_groups']:
        assert set(group['fitting_indices']).isdisjoint(group['held_out_indices']) and set(group['fitting_indices']+group['held_out_indices'])<=set(a)
        seen.extend(group['held_out_indices'])
    assert sorted(seen)==sorted(bundle['matched_indices'])
    poisoned=copy.deepcopy(entries)
    for i in set(range(350))-set(map(int,a)):
        poisoned[i]['label_geometry']=dict(center=[-999,-999],axes=[999,999],vectors=[[1,0],[0,1]]);poisoned[i]['diagnostic_nearest_component']=-1
    assert new.fit_bundle(poisoned,a,cfg,42)==bundle
    source_counts=new.counts(entries,truth,b,bundle,0,cfg);baseline_counts=new.base.counts(entries,truth,b,new.base.fit_models(entries,a,cfg),cfg)
    assert np.array_equal(source_counts,baseline_counts)
    blocked=False
    try:open(new.ROOT/'data/Class8/Test/0001.PNG','rb')
    except RuntimeError as exc:blocked='Round29 forbids' in str(exc)
    assert blocked
    proof=dict(passed=True,input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),weight_shape_floor_mean_and_constant_cases_verified=True,
        fitting_label_isolation_verified=True,crossfit_disjoint_and_complete=True,uniform_models_exact=True,classifier_pose_unchanged=True,uniform_mask_counts_exact=True,test_guard_verified=True,
        official_test_loaded=False,neural_training=False)
    new.hw2.write_json(new.OUT/'preflight.json',proof);print(json.dumps(proof),flush=True)
if __name__=='__main__':
    with threadpool_limits(2):main()

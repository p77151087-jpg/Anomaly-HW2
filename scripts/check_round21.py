"""Independently rasterize serialized short-axis predictions and check fold isolation."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import width_v21 as new
import numpy as np,joblib
import hw2,optimize_hw2 as v2
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits


def dense(shapes):
    yy,xx=np.mgrid[:512,:512];result=np.zeros((512,512),bool)
    for s in shapes:
        delta=np.stack((yy-s['center'][0],xx-s['center'][1]),axis=-1);z=delta@s['vectors'];axes=np.maximum(s['axes'],1.)
        result|=(z[...,0]/axes[0])**2+(z[...,1]/axes[1])**2<=1.
    return result


def direct(p,t):
    return np.array([np.count_nonzero(p&t),np.count_nonzero(p&~t),np.count_nonzero(~p&t),np.count_nonzero(~p&~t)],np.int64)


def check_crossfit(groups,manifest,parent):
    seen=[]
    for f in groups:
        a,b=set(f['fitting_indices']),set(f['held_out_indices']);assert a.isdisjoint(b) and a|b==set(parent);seen.extend(b)
    assert sorted(seen)==sorted(parent)
    for row in manifest:
        f=groups[row['teacher_fold']];assert row['image_index'] in f['held_out_indices'] and row['image_index'] not in f['fitting_indices']


def main():
    new.install_guard();p=new.prepare();entries,truth,arrays=new.load();labels=np.array([e['defective'] for e in entries]);g=v2.read(new.OUT/'repeat_gate.json')
    partitions=[2120]+([22120] if g['repeat_teacher_partition'] else []);rows=[];verified=0;hashes={}
    for n,d in p['ae_checkpoint_sha256'].items():assert new.sha(hw2.RESULTS/n)==d
    for part in partitions:
        for fs in new.FOLD_SEEDS:
            r=v2.read(new.OUT/f'teacher{part}/validation_{fs}.json');old=v2.read(hw2.RESULTS/f'optimization_v13/baseline/validation_{fs}.json')
            folds=list(StratifiedKFold(5,shuffle=True,random_state=fs).split(np.arange(350),labels))
            for f,(fit,held),ref in zip(r['folds'],folds,old['folds']):
                a,b=train_test_split(fit,test_size=.25,random_state=fs+f['fold'],stratify=labels[fit])
                assert fit.tolist()==f['fitting_indices']==ref['fitting_indices'] and held.tolist()==f['held_out_indices']==ref['held_out_indices']
                assert a.tolist()==f['inner_fitting_indices'] and b.tolist()==f['inner_validation_indices']
                check_crossfit(f['teacher_cross_fitting'],f['teacher_manifest'],fit);check_crossfit(f['inner_teacher_cross_fitting'],f['inner_teacher_manifest'],a)
                assert [z['config'] for z in f['inner_candidates']]==new.CONFIGS
                selected=max(f['inner_candidates'],key=lambda z:z['metrics']['f1'])['config'];assert selected==f['selected']
                path=new.OUT/f['checkpoint'];assert new.sha(path)==f['checkpoint_sha256'];hashes[f['checkpoint']]=f['checkpoint_sha256'];model=joblib.load(path)
                assert model['fitting_indices']==fit.tolist() and model['source_sha256']==new.sha(ROOT/'width_v21.py') and model['input_protocol_sha256']==new.sha(new.OUT/'input_protocol.json')
                assert model['selected']==selected
                baseline=dict(model,corrector=None,selected=new.CONFIGS[0])
                counts=[];bc=[]
                for i in held:
                    entry={'components':entries[i]['components']};shapes=new.predict_shapes(entry,int(i),arrays,model)
                    prediction=dense(shapes);assert np.array_equal(prediction,new.diag.render(shapes));counts.append(direct(prediction,truth[i]))
                    base_shapes=new.predict_shapes(entry,int(i),arrays,baseline);bc.append(direct(dense(base_shapes),truth[i]))
                    for shape,base_shape in zip(shapes,base_shapes):
                        assert np.array_equal(shape['center'],base_shape['center']) and np.array_equal(shape['vectors'],base_shape['vectors']) and shape['axes'][1]==base_shape['axes'][1]
                        assert .8-1e-10<=shape['axes'][0]/base_shape['axes'][0]<=1.25+1e-10
                    poisoned=dict(entry,label_geometry={'axes':[999.,999.],'center':[-999.,-999.]},defective=not entries[i]['defective'],diagnostic_nearest_component=-1)
                    assert np.array_equal(new.diag.render(new.predict_shapes(poisoned,int(i),arrays,model)),prediction)
                assert np.array_equal(counts,f['held_out_counts']) and np.array_equal(bc,f['baseline_counts']) and np.array_equal(bc,ref['held_out_counts'])
                assert hw2.confusion_metrics(*np.sum(counts,0))==f['held_out']
                assert np.array_equal(new.counts(entries,truth,fit,arrays,model),f['fitting_counts']);verified+=len(held)
            assert hw2.confusion_metrics(*np.sum([np.sum(f['held_out_counts'],0) for f in r['folds']],0))==r['out_of_fold']
        rows.extend(new.summarize(part))
    repeat,recomputed=new.gate(2120);assert repeat==g['repeat_teacher_partition'] and recomputed==g['rows']
    adopt=repeat and new.gate(22120)[0]
    result=dict(passed=True,adopt_candidate=adopt,experiments=rows,held_image_predictions_verified=verified,unique_validation_images=350,
        checkpoints_sha256=hashes,independent_dense_masks=True,inference_label_independence_verified=True,teacher_crossfit_and_outer_isolation_verified=True,
        baseline_exactly_matches_frozen_reference=True,repeat_gate=g,source_sha256=p['source_sha256'],input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),official_test_loaded=False,limitations=p['limitations'])
    hw2.write_json(new.OUT/'verification.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    with threadpool_limits(2):main()

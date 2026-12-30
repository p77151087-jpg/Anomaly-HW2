"""Nested, cross-fitted joint-axis correction with ridge and shallow boosting.

The neural detector is frozen. Only fitting-fold weak Train labels supervise
the residual correction. No official Test images are opened.
"""
from __future__ import annotations
import argparse,hashlib,time
from pathlib import Path
import joblib,numpy as np
from scipy.ndimage import map_coordinates
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import width_v21 as previous
import hw2,optimize_hw2 as v2,multiscale_hw2 as multi,bottleneck_hw2 as diag,round4_hw2 as v4

ROOT=hw2.ROOT
OUT=hw2.RESULTS/'optimization_v22'
FOLD_SEEDS=previous.FOLD_SEEDS
CONFIGS=[dict(kind='identity',strength=0.)]
CONFIGS += [dict(kind='ridge',alpha=100.,strength=s) for s in (.5,1.)]
CONFIGS += [dict(kind='boost',max_depth=2,min_samples_leaf=leaf,l2_regularization=l2,max_iter=n,learning_rate=.05,strength=s)
            for leaf,l2,n in [(20,10.,80),(30,30.,40)] for s in (.5,1.)]
FAMILIES={'primary':list(range(7)),'linear':[0,1,2],'boost':[0,3,4,5,6]}
SOURCES=['axis_v22.py','scripts/check_round22.py','scripts/run_round22.py','qa/preflight_axis22.py']
DEPENDENCIES=previous.DEPENDENCIES+['width_v21.py','scripts/check_round21.py']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install_guard():
    import sys
    forbidden=(ROOT/'data/Class8/Test').resolve()
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,Path)):
            p=Path(args[0]).resolve()
            if p==forbidden or forbidden in p.parents:raise RuntimeError('Round22 excludes official Test.')
    sys.addaudithook(audit)


def prepare():
    path=OUT/'input_protocol.json'
    if path.exists():
        p=v2.read(path);assert p['candidates']==CONFIGS and p['families']==FAMILIES
        for n,d in {**p['source_sha256'],**p['dependency_sha256']}.items():assert sha(ROOT/n)==d,n
        assert sha(previous.COMPONENTS)==p['components_sha256']
        for n,d in p['cache_sha256'].items():assert sha(v2.CACHE/n)==d,n
        for n,d in p['baseline_sha256'].items():assert sha(hw2.RESULTS/n)==d,n
        return p
    old=v2.read(hw2.RESULTS/'optimization_v4/frozen_selection.json')
    p=dict(candidates=CONFIGS,families=FAMILIES,geometry_config=old['config'],source_sha256={n:sha(ROOT/n) for n in SOURCES},
        dependency_sha256={n:sha(ROOT/n) for n in DEPENDENCIES},components_sha256=sha(previous.COMPONENTS),
        cache_sha256={n:sha(v2.CACHE/n) for n in ['denoise_seed42.npy','denoise_seed123.npy','truth.npy']},
        baseline_sha256={f'optimization_v13/baseline/validation_{s}.json':sha(hw2.RESULTS/f'optimization_v13/baseline/validation_{s}.json') for s in FOLD_SEEDS},
        ae_checkpoint_sha256=old['checkpoint_sha256'],fold_seeds=list(FOLD_SEEDS),teacher_partition_seed=2120,
        feature_count=39,axis_bounds=[[2.,4.],[50.,120.]],maximum_multiplicative_correction=1.25,
        primary='Inner210 cross-fitted teachers train correction; inner70 selects among seven including identity; outer280 teachers and corrector refit; outer70 assessed once.',
        description='24 Round21 transverse residual features plus 15 longitudinal features sampled 49x97 at +/-1.5 predicted long axis. Predict both log weak-axis/teacher-axis ratios. Center, orientation and component filter are fixed.',
        boosting_budget='Depth2, leaf>=20, L2>=10, 40 or80 fixed boosting iterations, rate.05; early_stopping=False; no automatic sample-level validation.',
        gates=dict(minimum_gain_each_partition=.003,paired_95_lower_positive=True,maximum_fitting_minus_held=.10,normal_false_not_increased=True),
        replication='Only primary clears every fixed gate on both partitions: repeat teacher partition seed22120. Adoption requires both teacher seeds pass.',
        official_test_loaded=False,neural_weights_fixed=True,
        technical_reference='https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html',
        limitations='Adaptive reuse of the same 350-image pool; two partitions overlap and are not independent datasets. Weak ellipses are not precise defect masks. Supervised postprocessing with Train weak labels; not fully unsupervised.')
    OUT.mkdir(parents=True,exist_ok=True);hw2.write_json(path,p);return p


def profile(arrays,index,shape):
    transverse=previous.profile(arrays,index,shape)
    minor=np.linspace(-48.,48.,49);major=np.linspace(-1.5,1.5,97)*shape['axes'][1]
    v,u=np.meshgrid(minor,major,indexing='ij')
    coords=np.asarray(shape['center'])[:,None,None]+np.einsum('ab,bhw->ahw',shape['vectors'],np.stack([v,u]))
    signed=(map_coordinates(arrays[0][index],coords,order=1,mode='reflect')+map_coordinates(arrays[1][index],coords,order=1,mode='reflect'))/2.
    out=list(transverse)
    # Energy is restricted to the predicted transverse support. Endpoints are
    # measured in the predicted frame, without any ground-truth coordinates.
    for channel in [np.maximum(signed-.008,0),np.maximum(-signed-.008,0),np.maximum(np.abs(signed)-.008,0)]:
        energy=channel.astype(np.float64)**2*(np.abs(minor[:,None])<=shape['axes'][0])
        weight=energy.sum(0);mass=weight.sum()+1e-12;cdf=np.cumsum(weight)/mass
        widths=[(major[min(np.searchsorted(cdf,hi),96)]-major[min(np.searchsorted(cdf,lo),96)])/max(shape['axes'][1],1.)
                for lo,hi in [(.1,.9),(.05,.95)]]
        mean=(weight*major).sum()/mass
        spread=np.sqrt((weight*(major-mean)**2).sum()/mass)/max(shape['axes'][1],1.)
        tail=weight[np.abs(major)>shape['axes'][1]].sum()/mass
        out += [*widths,float(spread),float(tail),float(mean/max(shape['axes'][1],1.))]
    result=np.asarray(out,np.float64);assert result.shape==(39,) and np.isfinite(result).all()
    return result


def rows_digest(x,y):return hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()


def crossfit_rows(entries,indices,arrays,geometry,seed):
    indices=np.asarray(indices);labels=np.array([entries[i]['defective'] for i in indices]);x=[];y=[];groups=[];manifest=[]
    for fold,(a,b) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed).split(indices,labels)):
        train,held=indices[a],indices[b];models=multi.fit(entries,train,geometry)
        groups.append(dict(fold=fold,fitting_indices=train.tolist(),held_out_indices=held.tolist()))
        for i in held:
            e=entries[i];j=e.get('diagnostic_nearest_component')
            if j is None or np.linalg.norm(np.asarray(e['components'][j]['center'])-e['label_geometry']['center'])>10:continue
            shape=next((s for s in diag.shapes({'components':e['components']},models,geometry) if s['component_index']==j),None)
            if shape is None:continue
            x.append(profile(arrays,int(i),shape));y.append(np.log(np.maximum(e['label_geometry']['axes'],1.)/shape['axes']))
            manifest.append(dict(image_index=int(i),component_index=j,teacher_fold=fold))
    return np.asarray(x),np.asarray(y),groups,manifest


def fit_corrector(x,y,config):
    if config['kind']=='identity':return None
    if config['kind']=='ridge':return make_pipeline(StandardScaler(),Ridge(alpha=config['alpha'])).fit(x,y)
    params={k:config[k] for k in ['max_depth','min_samples_leaf','l2_regularization','max_iter','learning_rate']}
    return MultiOutputRegressor(HistGradientBoostingRegressor(**params,early_stopping=False,random_state=42)).fit(x,y)


def bundle(models,corrector,config,geometry):return previous.bundle(models,corrector,config,geometry)


def predict_shapes(entry,index,arrays,model):
    shapes=diag.shapes({'components':entry['components']},v4.restore(model['teacher']),model['geometry'])
    if model['corrector'] is not None and shapes:
        delta=model['corrector'].predict(np.array([profile(arrays,index,s) for s in shapes]))*model['selected']['strength']
        for s,d in zip(shapes,delta):
            s['axes']=np.clip(s['axes']*np.exp(np.clip(d,-np.log(1.25),np.log(1.25))),[2.,4.],[50.,120.])
    return shapes


def counts(entries,truth,indices,arrays,model):return np.array([v2.direct_metrics(diag.render(predict_shapes({'components':entries[i]['components']},int(i),arrays,model)),truth[i]) for i in indices])


def validate(partition_seed=2120):
    p=prepare();entries,truth,arrays=previous.load();labels=np.array([e['defective'] for e in entries]);started=time.time()
    for fs in FOLD_SEEDS:
        dest=OUT/f'teacher{partition_seed}';dest.mkdir(exist_ok=True);path=dest/f'validation_{fs}.json'
        if path.exists() and len(v2.read(path)['folds'])==5:continue
        assert not path.exists(),'Interrupted fold needs explicit reviewed restart.'
        report=dict(fold_seed=fs,partition_seed=partition_seed,folds=[],official_test_loaded=False,input_protocol_sha256=sha(OUT/'input_protocol.json'))
        for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=fs).split(np.arange(350),labels)):
            a,b=train_test_split(fit,test_size=.25,random_state=fs+fold,stratify=labels[fit])
            x,y,inner_groups,inner_manifest=crossfit_rows(entries,a,arrays,p['geometry_config'],partition_seed+fold)
            teacher=multi.fit(entries,a,p['geometry_config']);scores=[]
            for config in CONFIGS:
                model=bundle(teacher,fit_corrector(x,y,config),config,p['geometry_config']);c=counts(entries,truth,b,arrays,model)
                scores.append(dict(config=config,counts=c.tolist(),metrics=hw2.confusion_metrics(*c.sum(0))))
            inner_digest=rows_digest(x,y)
            x,y,groups,manifest=crossfit_rows(entries,fit,arrays,p['geometry_config'],partition_seed+100+fold)
            teacher=multi.fit(entries,fit,p['geometry_config']);baseline=bundle(teacher,None,CONFIGS[0],p['geometry_config']);bc=counts(entries,truth,held,arrays,baseline)
            outputs={}
            for family,allowed in FAMILIES.items():
                selected=max((scores[i] for i in allowed),key=lambda z:z['metrics']['f1'])['config']
                model=bundle(teacher,fit_corrector(x,y,selected),selected,p['geometry_config'])
                model.update(fitting_indices=fit.tolist(),source_sha256=sha(__file__),input_protocol_sha256=sha(OUT/'input_protocol.json'),training_rows_sha256=rows_digest(x,y))
                hc=counts(entries,truth,held,arrays,model);tc=counts(entries,truth,fit,arrays,model)
                checkpoint=dest/f'{fs}_fold{fold}_{family}.joblib';joblib.dump(model,checkpoint)
                assert np.array_equal(counts(entries,truth,held,arrays,joblib.load(checkpoint)),hc)
                outputs[family]=dict(selected=selected,checkpoint=checkpoint.relative_to(OUT).as_posix(),checkpoint_sha256=sha(checkpoint),held_out_counts=hc.tolist(),fitting_counts=tc.tolist(),held_out=hw2.confusion_metrics(*hc.sum(0)),fitting=hw2.confusion_metrics(*tc.sum(0)))
            row=dict(fold=fold,fitting_indices=fit.tolist(),held_out_indices=held.tolist(),inner_fitting_indices=a.tolist(),inner_validation_indices=b.tolist(),
                inner_candidates=scores,teacher_cross_fitting=groups,inner_teacher_cross_fitting=inner_groups,teacher_manifest=manifest,inner_teacher_manifest=inner_manifest,
                training_rows_sha256=rows_digest(x,y),inner_training_rows_sha256=inner_digest,correction_training_rows=len(y),baseline_counts=bc.tolist(),families=outputs)
            report['folds'].append(row);hw2.write_json(path,report)
            print(dict(partition=partition_seed,fold_seed=fs,fold=fold,rows=len(y),primary=outputs['primary']['selected'],held=outputs['primary']['held_out']['f1'],fit=outputs['primary']['fitting']['f1'],seconds=round(time.time()-started,1)),flush=True)


def summarize(partition_seed=2120):
    from scripts.check_round7 import paired
    rows=[]
    for fs in FOLD_SEEDS:
        r=v2.read(OUT/f'teacher{partition_seed}/validation_{fs}.json')
        for family in FAMILIES:
            a=np.zeros((350,4),np.int64);b=np.zeros_like(a)
            for f in r['folds']:a[f['held_out_indices']]=f['baseline_counts'];b[f['held_out_indices']]=f['families'][family]['held_out_counts']
            rows.append(dict(family=family,fold_seed=fs,partition_seed=partition_seed,held_out=hw2.confusion_metrics(*b.sum(0)),baseline=hw2.confusion_metrics(*a.sum(0)),difference=hw2.confusion_metrics(*b.sum(0))['f1']-hw2.confusion_metrics(*a.sum(0))['f1'],paired_95=paired(a,b),
                maximum_fitting_minus_held=max(f['families'][family]['fitting']['f1']-f['families'][family]['held_out']['f1'] for f in r['folds']),normal_false_images=int((b[:200,1]>0).sum()),baseline_normal_false_images=int((a[:200,1]>0).sum()),selections=[f['families'][family]['selected'] for f in r['folds']]))
    return rows


def gate(partition_seed):
    rows=summarize(partition_seed);primary=[r for r in rows if r['family']=='primary']
    return all(r['difference']>.003 and r['paired_95'][0]>0 and r['maximum_fitting_minus_held']<.10 and r['normal_false_images']<=r['baseline_normal_false_images'] for r in primary),rows


def run():
    validate();repeat,rows=gate(2120);hw2.write_json(OUT/'repeat_gate.json',dict(repeat_teacher_partition=repeat,rows=rows,official_test_loaded=False))
    if repeat:validate(22120)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run']);args=parser.parse_args();install_guard()
    with threadpool_limits(2):prepare() if args.command=='prepare' else run()

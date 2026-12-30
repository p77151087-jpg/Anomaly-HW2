"""Cross-fitted, shrinkage-controlled short-axis correction from residual profiles.

Inference uses components and residual pixels only. Real weak labels are used
inside fitting groups, with out-of-fold teacher outputs for correction targets.
"""
from __future__ import annotations
import argparse,hashlib,time
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import joblib
import hw2,optimize_hw2 as v2,multiscale_hw2 as multi,bottleneck_hw2 as diag,round4_hw2 as v4

ROOT=hw2.ROOT
OUT=hw2.RESULTS/'optimization_v21'
COMPONENTS=hw2.RESULTS/'optimization_v13/baseline/validation_components.json'
FOLD_SEEDS=(20261006,20261016)
CONFIGS=[dict(alpha=0.,strength=0.)]+[dict(alpha=a,strength=s) for a in (1.,10.,100.) for s in (.5,1.)]
SOURCES=['width_v21.py','scripts/check_round21.py','scripts/run_round21.py']
DEPENDENCIES=['hw2.py','optimize_hw2.py','multiscale_hw2.py','bottleneck_hw2.py','geometry_hw2.py','round4_hw2.py','scripts/check_round7.py']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def install_guard():
    import sys
    forbidden=(ROOT/'data/Class8/Test').resolve()
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,Path)):
            p=Path(args[0]).resolve()
            if p==forbidden or forbidden in p.parents:raise RuntimeError('Round21 excludes official Test.')
    sys.addaudithook(audit)


def prepare():
    path=OUT/'input_protocol.json'
    if path.exists():
        p=v2.read(path);assert p['candidates']==CONFIGS
        for n,d in {**p['source_sha256'],**p['dependency_sha256']}.items():assert sha(ROOT/n)==d,n
        assert sha(COMPONENTS)==p['components_sha256']
        for n,d in p['cache_sha256'].items():assert sha(v2.CACHE/n)==d,n
        for n,d in p['baseline_sha256'].items():assert sha(hw2.RESULTS/n)==d,n
        return p
    old=v2.read(hw2.RESULTS/'optimization_v4/frozen_selection.json')
    p=dict(candidates=CONFIGS,geometry_config=old['config'],source_sha256={n:sha(ROOT/n) for n in SOURCES},
        dependency_sha256={n:sha(ROOT/n) for n in DEPENDENCIES},components_sha256=sha(COMPONENTS),
        cache_sha256={n:sha(v2.CACHE/n) for n in ['denoise_seed42.npy','denoise_seed123.npy','truth.npy']},
        baseline_sha256={f'optimization_v13/baseline/validation_{s}.json':sha(hw2.RESULTS/f'optimization_v13/baseline/validation_{s}.json') for s in FOLD_SEEDS},
        ae_checkpoint_sha256=old['checkpoint_sha256'],fold_seeds=list(FOLD_SEEDS),maximum_multiplicative_correction=1.25,
        primary='Inner70 selects zero or six regularized width corrections; outer280 refit with three teacher cross-fits; outer70 evaluated once',
        teacher_crossfit_seed=2120,replication='If both splits clear fixed baseline gates, repeat teacher cross-fitting seed22120; no NN training.',
        description='49x65 signed-residual samples in the predicted ellipse frame; positive/negative/absolute cross-section energy widths, centerline variation and tail fractions; standardized ridge predicts log weak-label short-axis/teacher short-axis; clipped +/-log(1.25). Only short axis changes.',
        neural_weights_fixed=True,official_test_loaded=False,
        limitations='Same validation pool reused adaptively; outer folds overlap across partitions. Labels are weak ellipses, not precise defect masks. Deterministic ridge partition replication is robustness, not independent unseen-data confirmation.')
    OUT.mkdir(parents=True,exist_ok=True);hw2.write_json(path,p);return p


def load():
    return v2.read(COMPONENTS),np.load(v2.CACHE/'truth.npy',mmap_mode='r'),[
        np.load(v2.CACHE/n,mmap_mode='r') for n in ['denoise_seed42.npy','denoise_seed123.npy']]


def profile(arrays,index,shape):
    # Coordinates are computed solely from the predicted ellipse.
    minor=np.linspace(-48.,48.,49);major=np.linspace(-1.,1.,65)*shape['axes'][1]
    v,u=np.meshgrid(minor,major,indexing='ij')
    coords=np.asarray(shape['center'])[:,None,None]+np.einsum('ab,bhw->ahw',shape['vectors'],np.stack([v,u]))
    signed=(map_coordinates(arrays[0][index],coords,order=1,mode='reflect')+map_coordinates(arrays[1][index],coords,order=1,mode='reflect'))/2.
    features=[np.log(max(shape['axes'][0],1.)),np.log(max(shape['axes'][1],1.)),shape['axes'][0]/max(shape['axes'][1],1.)]
    for channel in [np.maximum(signed-.008,0),np.maximum(-signed-.008,0),np.maximum(np.abs(signed)-.008,0)]:
        energy=channel.astype(np.float64)**2;column=energy.sum(0)+1e-12;mass=energy.sum()+1e-12
        center=(energy*minor[:,None]).sum(0)/column
        spread=np.sqrt((energy*(minor[:,None]-center)**2).sum(0)/column)
        w=energy.sum(1);cdf=np.cumsum(w)/(w.sum()+1e-12)
        widths=[minor[min(np.searchsorted(cdf,hi),48)]-minor[min(np.searchsorted(cdf,lo),48)] for lo,hi in [(.1,.9),(.05,.95),(.025,.975)]]
        features += [*widths,float(np.sqrt((column*spread**2).sum()/column.sum())),
            float(np.sqrt((column*(center-(column*center).sum()/column.sum())**2).sum()/column.sum())),
            float(energy[np.abs(minor)>shape['axes'][0]].sum()/mass),float(np.sqrt(mass/energy.size))]
    return np.asarray(features,np.float64)


def crossfit_rows(entries,indices,arrays,geometry,seed):
    indices=np.asarray(indices);labels=np.array([entries[i]['defective'] for i in indices]);x=[];y=[];assignments=[];manifest=[]
    for fold,(a,b) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed).split(indices,labels)):
        train,held=indices[a],indices[b];models=multi.fit(entries,train,geometry)
        assignments.append(dict(fold=fold,fitting_indices=train.tolist(),held_out_indices=held.tolist()))
        for i in held:
            entry=entries[i];nearest=entry.get('diagnostic_nearest_component')
            if nearest is None:continue
            if np.linalg.norm(np.asarray(entry['components'][nearest]['center'])-entry['label_geometry']['center'])>10:continue
            shapes=diag.shapes({'components':entry['components']},models,geometry)
            chosen=next((s for s in shapes if s['component_index']==nearest),None)
            if chosen is None:continue
            x.append(profile(arrays,int(i),chosen));y.append(np.log(max(entry['label_geometry']['axes'][0],1.)/chosen['axes'][0]))
            manifest.append(dict(image_index=int(i),component_index=nearest,teacher_fold=fold))
    return np.asarray(x),np.asarray(y),assignments,manifest


def fit_corrector(x,y,config):
    if config['strength']==0:return None
    return make_pipeline(StandardScaler(),Ridge(alpha=config['alpha'])).fit(x,y)


def predict_shapes(entry,index,arrays,bundle):
    shapes=diag.shapes({'components':entry['components']},v4.restore(bundle['teacher']),bundle['geometry'])
    corrector=bundle['corrector'];config=bundle['selected']
    if corrector is not None and shapes:
        delta=corrector.predict(np.array([profile(arrays,index,s) for s in shapes]))*config['strength']
        for s,d in zip(shapes,delta):
            axes=s['axes'].copy();axes[0]=np.clip(axes[0]*np.exp(np.clip(d,-np.log(1.25),np.log(1.25))),2.,50.);s['axes']=axes
    return shapes


def counts(entries,truth,indices,arrays,bundle):
    return np.array([v2.direct_metrics(diag.render(predict_shapes({'components':entries[i]['components']},int(i),arrays,bundle)),truth[i]) for i in indices])


def bundle(models,corrector,config,geometry):
    return dict(teacher=[v4.export(m,'classifier' if i==1 else 'regression') for i,m in enumerate(models)],corrector=corrector,selected=config,geometry=geometry)


def validate(partition_seed=2120):
    p=prepare();entries,truth,arrays=load();labels=np.array([e['defective'] for e in entries]);start=time.time()
    for fs in FOLD_SEEDS:
        dest=OUT/f'teacher{partition_seed}';dest.mkdir(exist_ok=True)
        path=dest/f'validation_{fs}.json'
        if path.exists() and len(v2.read(path)['folds'])==5:continue
        assert not path.exists(),'Interrupted fold run needs explicit reviewed restart.'
        report=dict(fold_seed=fs,partition_seed=partition_seed,folds=[],official_test_loaded=False,source_sha256=sha(__file__),input_protocol_sha256=sha(OUT/'input_protocol.json'))
        for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=fs).split(np.arange(350),labels)):
            a,b=train_test_split(fit,test_size=.25,random_state=fs+fold,stratify=labels[fit])
            x,y,inner_assign,inner_manifest=crossfit_rows(entries,a,arrays,p['geometry_config'],partition_seed+fold)
            teacher=multi.fit(entries,a,p['geometry_config']);scores=[]
            for config in CONFIGS:
                candidate=bundle(teacher,fit_corrector(x,y,config),config,p['geometry_config']);c=counts(entries,truth,b,arrays,candidate)
                scores.append(dict(config=config,counts=c.tolist(),metrics=hw2.confusion_metrics(*c.sum(0))))
            selected=max(scores,key=lambda z:z['metrics']['f1'])['config']
            x,y,assign,manifest=crossfit_rows(entries,fit,arrays,p['geometry_config'],partition_seed+100+fold)
            teacher=multi.fit(entries,fit,p['geometry_config']);model=bundle(teacher,fit_corrector(x,y,selected),selected,p['geometry_config'])
            model.update(fitting_indices=fit.tolist(),source_sha256=sha(__file__),input_protocol_sha256=sha(OUT/'input_protocol.json'))
            baseline=bundle(teacher,None,CONFIGS[0],p['geometry_config'])
            hc=counts(entries,truth,held,arrays,model);tc=counts(entries,truth,fit,arrays,model);bc=counts(entries,truth,held,arrays,baseline)
            checkpoint=dest/f'{fs}_fold{fold}.joblib';joblib.dump(model,checkpoint)
            restored=joblib.load(checkpoint);assert np.array_equal(counts(entries,truth,held,arrays,restored),hc)
            row=dict(fold=fold,fitting_indices=fit.tolist(),held_out_indices=held.tolist(),inner_fitting_indices=a.tolist(),inner_validation_indices=b.tolist(),
                selected=selected,inner_candidates=scores,teacher_cross_fitting=assign,inner_teacher_cross_fitting=inner_assign,teacher_manifest=manifest,inner_teacher_manifest=inner_manifest,
                correction_training_rows=len(y),checkpoint=checkpoint.relative_to(OUT).as_posix(),checkpoint_sha256=sha(checkpoint),
                held_out_counts=hc.tolist(),baseline_counts=bc.tolist(),fitting_counts=tc.tolist(),held_out=hw2.confusion_metrics(*hc.sum(0)),fitting=hw2.confusion_metrics(*tc.sum(0)))
            report['folds'].append(row)
            report['out_of_fold']=hw2.confusion_metrics(*np.sum([np.sum(f['held_out_counts'],0) for f in report['folds']],0))
            hw2.write_json(path,report);print(dict(direction='width',partition_seed=partition_seed,fold_seed=fs,fold=fold,selected=selected,held=row['held_out']['f1'],fit=row['fitting']['f1'],seconds=round(time.time()-start,1)),flush=True)


def summarize(partition_seed=2120):
    from scripts.check_round7 import paired
    rows=[]
    for fs in FOLD_SEEDS:
        r=v2.read(OUT/f'teacher{partition_seed}/validation_{fs}.json');a=np.zeros((350,4),np.int64);b=np.zeros_like(a)
        for f in r['folds']:a[f['held_out_indices']]=f['baseline_counts'];b[f['held_out_indices']]=f['held_out_counts']
        rows.append(dict(fold_seed=fs,partition_seed=partition_seed,held_out=hw2.confusion_metrics(*b.sum(0)),baseline=hw2.confusion_metrics(*a.sum(0)),
            difference=hw2.confusion_metrics(*b.sum(0))['f1']-hw2.confusion_metrics(*a.sum(0))['f1'],paired_95=paired(a,b),
            maximum_fitting_minus_held=max(f['fitting']['f1']-f['held_out']['f1'] for f in r['folds']),normal_false_images=int((b[:200,1]>0).sum()),
            baseline_normal_false_images=int((a[:200,1]>0).sum()),selections=[f['selected'] for f in r['folds']]))
    return rows


def gate(partition_seed):
    rows=summarize(partition_seed)
    return all(x['difference']>.003 and x['paired_95'][0]>0 and x['maximum_fitting_minus_held']<.10 and x['normal_false_images']<=x['baseline_normal_false_images'] for x in rows),rows


def run():
    validate();repeat,rows=gate(2120)
    hw2.write_json(OUT/'repeat_gate.json',dict(repeat_teacher_partition=repeat,rows=rows,official_test_loaded=False))
    if repeat:validate(22120)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run']);args=parser.parse_args()
    install_guard()
    with threadpool_limits(2):prepare() if args.command=='prepare' else run()

"""Cross-fitted residual reweighting of frozen-detector ellipse axis regression.

Weights use fitting-only weak Train labels. This is a one-pass Cauchy-shaped
reweighting experiment, not iterative robust-loss optimization or label repair.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold,StratifiedKFold,train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.kernel_ridge import KernelRidge
from threadpoolctl import threadpool_limits
import ssim_v24 as base

hw2=base.hw2;v2=base.v2;multi=base.multi;v4=base.v4;ROOT=hw2.ROOT
OUT=hw2.RESULTS/'optimization_v29';ORIGINAL=base.ORIGINAL
SEEDS=(42,123);FOLDS=(20261006,20261016);INNER=2920;INNER_REPLICATION=22920
ARMS=[dict(index=0,strength=0.,name='uniform_original'),dict(index=1,strength=.5,name='half_reweight'),dict(index=2,strength=1.,name='full_reweight')]
SETTINGS=dict(features='frozen ratio_kernel8 features; weak short and long axes divided by raw candidate long axis',
    crossfit='3fold KFold on matched fitting defect images only; StandardScaler and KRR refit on each crossfit training group; calibration seeds42/123',
    scale='peraxis median residual center and1.4826*MAD of crossfitted residual; ratio scale floor0.01',
    weights='r=clip(1/(1+mean(((OOF residual-median)/scale)^2)),0.1,1);w=(1-strength)+strength*r;normalize mean1',
    estimator='original StandardScaler and RBF KernelRidge alpha0.001 gamma0.25/8; one weighted refit; no target or feature centering changes',
    frozen='all AEs,score maps,candidates,filter,pose,centers,orientations,axis clipping,features and hyperparameters fixed;only two axis regressions reweighted',
    diagnostics='fitting axis-ratio MSE,baseline crossfit MSE,weight distribution and effective sample size;crossfit baseline error is not held performance of weighted model')
GATES=dict(minimum_gain=.003,all_four_seed_partition_combinations=True,paired_95_lower_positive=True,maximum_fit_minus_held=.10,
    no_more_normal_false_images=True,minimum_effective_sample_fraction=.50)
SOURCES=['robust_geometry_v29.py','qa/preflight_robust29.py','scripts/check_round29.py','scripts/run_round29.py']
DEPS=base.DEPS+['ssim_v24.py','scripts/check_round25.py','fourier_v25.py','qa/preflight_fourier25.py']
sha=base.sha;paired=base.paired

def guard():
    forbidden=(ROOT/'data/Class8/Test').resolve()
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,Path)):
            try:p=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
            except (ValueError,OSError):return
            if p==forbidden or forbidden in p.parents:raise RuntimeError('Round29 forbids official Test access.')
    sys.addaudithook(audit)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'input_protocol.json'
    if path.exists():
        p=v2.read(path)
        for n,h in {**p['source_sha256'],**p['dependency_sha256'],**p['input_sha256']}.items():assert sha(ROOT/n)==h,n
        assert p['settings']==SETTINGS and p['arms']==ARMS and p['gates']==GATES
        return p
    old=v2.read(hw2.RESULTS/'optimization_v28/verification.json');oldp=v2.read(hw2.RESULTS/'optimization_v28/input_protocol.json')
    assert old['passed'] and old['input_protocol_sha256']==sha(hw2.RESULTS/'optimization_v28/input_protocol.json')
    for n,h in {**oldp['source_sha256'],**oldp['dependency_sha256']}.items():assert sha(ROOT/n)==h,n
    frozen=v2.read(v4.OUT/'frozen_selection.json');cfg=frozen['config'];assert cfg==dict(form='ratio_kernel',alpha=.001,axis_only=True,gamma_factor=.25,pose_correction=True,filter=True)
    inputs=[hw2.RESULTS/'splits.json',v4.OUT/'frozen_selection.json',ORIGINAL/'validation_components.json',
        *[ORIGINAL/f'validation_{fs}.json' for fs in FOLDS],v2.CACHE/'truth.npy',hw2.RESULTS/'optimization_v28/verification.json',hw2.RESULTS/'optimization_v28/input_protocol.json']
    for n,h in frozen['checkpoint_sha256'].items():
        path2=hw2.RESULTS/n;assert sha(path2)==h;inputs.append(path2)
    for path2 in inputs:
        n=path2.relative_to(ROOT).as_posix()
        if n in oldp['input_sha256']:assert sha(path2)==oldp['input_sha256'][n]
    p=dict(source_sha256={n:sha(ROOT/n) for n in SOURCES},dependency_sha256={n:sha(ROOT/n) for n in DEPS},input_sha256={x.relative_to(ROOT).as_posix():sha(x) for x in inputs},
        settings=SETTINGS,arms=ARMS,gates=GATES,calibration_seeds=list(SEEDS),fold_seeds=list(FOLDS),inner_seed=INNER,replication_inner_seed=INNER_REPLICATION,
        geometry_config=cfg,original_checkpoint_sha256=frozen['checkpoint_sha256'],official_test_loaded=False,official_test_evaluation_rounds=5,neural_training=False,
        nested='Two calibration seeds times two outer5fold280/70 partitions. Inner210/70 selects uniform,half or full reweighting;all scales,weights and regressors use inner fitting images only. Refit outer280 and score70. Fixed-arm rows diagnostic;only all4primary pass triggers inner22920.',
        reference='https://docs.scipy.org/doc/scipy-1.16.1/reference/generated/scipy.optimize.least_squares.html',
        adaptation='Custom one-pass fitting-only crossfitted residual weighting with Cauchy-shaped influence;not scipy least_squares or full iterative Cauchy regression. Large OOF residuals may be legitimate rare geometry,not necessarily incorrect labels.',
        limitations='Same350 Train validation images reused extensively;partitions overlap and bootstrap omits adaptive search/fold dependence. Axis weighting and original filter/pose use fitting-only weak ellipses;whole pipeline supervised. No independent fresh data. ESS controls weight concentration,not proof against overfitting.')
    hw2.write_json(path,p);return p

def load():
    entries=v2.read(ORIGINAL/'validation_components.json');splits=v2.read(hw2.RESULTS/'splits.json')
    assert [e['image'] for e in entries]==[e['image'] for e in splits['validation_normal']+splits['validation_defective']]
    return entries,np.load(v2.CACHE/'truth.npy',mmap_mode='r')

def rows(entries,indices,cfg):
    ids=[];x=[];y=[]
    for i in indices:
        e=entries[int(i)];j=e.get('diagnostic_nearest_component')
        if j is None:continue
        c=e['components'][j]
        if np.linalg.norm(np.asarray(c['center'])-e['label_geometry']['center'])>10:continue
        ids.append(int(i));x.append(multi.inputs(c,cfg['form']));y.append(np.asarray(e['label_geometry']['axes'])/max(c['axes'][1],1.))
    assert len(ids)==len(set(ids)) and len(ids)>=3
    return np.asarray(ids),np.asarray(x,np.float64),np.asarray(y,np.float64)

def estimator(x,y,cfg,weights=None):
    model=make_pipeline(StandardScaler(),KernelRidge(alpha=cfg['alpha'],kernel='rbf',gamma=cfg['gamma_factor']/x.shape[1]))
    if weights is None:return model.fit(x,y)
    return model.fit(x,y,kernelridge__sample_weight=weights)

def weighting(residual):
    center=np.median(residual,axis=0);scale=np.maximum(1.4826*np.median(np.abs(residual-center),axis=0),.01)
    raw=np.clip(1/(1+np.mean(((residual-center)/scale)**2,axis=1)),.1,1.)
    weights=[];ess=[]
    for arm in ARMS:
        w=(1-arm['strength'])+arm['strength']*raw;w=w/w.mean();weights.append(w)
        ess.append(float(w.sum()**2/np.square(w).sum()/len(w)))
    return center,scale,raw,weights,ess

def fit_bundle(entries,indices,cfg,seed):
    ids,x,y=rows(entries,indices,cfg);oof=np.zeros_like(y);groups=[]
    for a,b in KFold(3,shuffle=True,random_state=seed).split(ids):
        model=estimator(x[a],y[a],cfg);oof[b]=model.predict(x[b]);groups.append(dict(fitting_indices=ids[a].tolist(),held_out_indices=ids[b].tolist()))
    center,scale,raw,weights,ess=weighting(oof-y);models=base.fit_models(entries,indices,cfg)
    regs=[models[0]]+[estimator(x,y,cfg,w) for w in weights[1:]]
    assert np.allclose(estimator(x,y,cfg).predict(x),models[0].predict(x),rtol=1e-9,atol=1e-10)
    specs=base.export_models(models)
    return dict(fitting_indices=list(map(int,indices)),calibration_seed=seed,matched_indices=ids.tolist(),crossfit_groups=groups,
        crossfit_predictions=oof.tolist(),crossfit_residual_center=center.tolist(),crossfit_residual_scale=scale.tolist(),raw_weights=raw.tolist(),
        normalized_weights=[w.tolist() for w in weights],effective_sample_fractions=ess,
        axis_fitting_mse=[float(np.mean((m.predict(x)-y)**2)) for m in regs],baseline_crossfit_axis_mse=float(np.mean((oof-y)**2)),
        regressors=[v4.export(m) for m in regs],classifier=specs[1],pose=specs[2],
        fitting_rows_sha256=hashlib.sha256(ids.tobytes()+x.tobytes()+y.tobytes()).hexdigest())

def specs_for(bundle,arm):return [bundle['regressors'][arm],bundle['classifier'],bundle['pose']]
def counts(entries,truth,indices,bundle,arm,cfg):return base.counts(entries,truth,indices,base.restore_models(specs_for(bundle,arm)),cfg)

def validate(seed,fs,inner=INNER):
    p=prepare();path=OUT/f'validation_{seed}_{fs}_{inner}.json'
    if path.exists():return
    entries,truth=load();labels=np.array([e['defective'] for e in entries]);cfg=p['geometry_config']
    report=dict(calibration_seed=seed,fold_seed=fs,inner_seed=inner,input_protocol_sha256=sha(OUT/'input_protocol.json'),folds=[],official_test_loaded=False)
    for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=fs).split(entries,labels)):
        a,b=train_test_split(fit,test_size=.25,stratify=labels[fit],random_state=inner+fold)
        ib=fit_bundle(entries,a,cfg,seed);history=[]
        for j in range(3):
            c=counts(entries,truth,b,ib,j,cfg);history.append(dict(candidate_index=j,inner_counts=c.tolist(),inner_f1=hw2.confusion_metrics(*c.sum(0))['f1']))
        selected=max(history,key=lambda q:q['inner_f1'])['candidate_index'];ob=fit_bundle(entries,fit,cfg,seed);candidates=[]
        for j in range(3):
            hc=counts(entries,truth,held,ob,j,cfg);fc=counts(entries,truth,fit,ob,j,cfg)
            candidates.append(dict(candidate_index=j,held_out_counts=hc.tolist(),fitting_counts=fc.tolist(),held_out=hw2.confusion_metrics(*hc.sum(0)),fitting=hw2.confusion_metrics(*fc.sum(0))))
        report['folds'].append(dict(fold=fold,fitting_indices=fit.tolist(),held_out_indices=held.tolist(),inner_fitting_indices=a.tolist(),inner_validation_indices=b.tolist(),inner_bundle=ib,outer_bundle=ob,
            inner_history=history,selected_index=selected,candidates=candidates,original_counts=candidates[0]['held_out_counts']))
        hw2.write_json(OUT/f'progress_{seed}_{fs}_{inner}.json',report);print(dict(calibration_seed=seed,partition=fs,fold=fold,selected_arm=selected,held_f1=candidates[selected]['held_out']['f1']),flush=True)
    hw2.write_json(path,report)

def summaries(inner=INNER):
    result=[]
    for seed in SEEDS:
        for fs in FOLDS:
            report=v2.read(OUT/f'validation_{seed}_{fs}_{inner}.json');original=np.zeros((350,4),np.int64)
            for f in report['folds']:original[f['held_out_indices']]=f['original_counts']
            of=hw2.confusion_metrics(*original.sum(0))['f1'];miness=min(min(f[b]['effective_sample_fractions']) for f in report['folds'] for b in ['inner_bundle','outer_bundle'])
            for arm in ['primary',0,1,2]:
                c=np.zeros_like(original);gaps=[];selected=[]
                for f in report['folds']:
                    j=f['selected_index'] if arm=='primary' else arm;v=f['candidates'][j];c[f['held_out_indices']]=v['held_out_counts'];gaps.append(v['fitting']['f1']-v['held_out']['f1']);selected.append(j)
                m=hw2.confusion_metrics(*c.sum(0));result.append(dict(arm=str(arm),calibration_seed=seed,fold_seed=fs,inner_seed=inner,held_out=m,original_f1=of,difference_original=m['f1']-of,
                    paired_original_95=paired(original,c),maximum_fit_minus_held=max(gaps),selected_indices=selected,minimum_effective_sample_fraction=miness,
                    normal_false_images=int(np.sum(c[:200,1]>0)),original_normal_false_images=int(np.sum(original[:200,1]>0))))
    return result

def gate(rows):
    primary=[r for r in rows if r['arm']=='primary'];assert len(primary)==4
    return all(r['difference_original']>.003 and r['paired_original_95'][0]>0 and r['maximum_fit_minus_held']<.10 and r['minimum_effective_sample_fraction']>=.50 and r['normal_false_images']<=r['original_normal_false_images'] for r in primary)

def run():
    prepare()
    for seed in SEEDS:
        for fs in FOLDS:validate(seed,fs)
    rows=summaries();passed=gate(rows);hw2.write_json(OUT/'summary.json',dict(rows=rows,first_gate_passed=passed,official_test_loaded=False))
    if passed:
        for seed in SEEDS:
            for fs in FOLDS:validate(seed,fs,INNER_REPLICATION)
        rows=summaries(INNER_REPLICATION);hw2.write_json(OUT/'replication_summary.json',dict(rows=rows,gate_passed=gate(rows),official_test_loaded=False))
    print(dict(first_gate_passed=passed),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','run']);args=parser.parse_args();guard()
    with threadpool_limits(2):
        if args.command=='prepare':prepare()
        else:run()

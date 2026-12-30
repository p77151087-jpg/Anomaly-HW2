"""Frozen-AE CW-SSIM scoring, Train-normal normalization, nested validation.

This adapts the CW-SSIM formula, not the paper's CW-SSIM-trained autoencoder.
No neural fitting, official Test access, or outer-held configuration selection.
"""
from __future__ import annotations
import argparse, hashlib, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import uniform_filter
import cv2
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits
import hw2, optimize_hw2 as v2, ensemble_hw2 as ensemble
import geometry_hw2 as geom, multiscale_hw2 as multi, round3_hw2 as v3, round4_hw2 as v4

ROOT=hw2.ROOT
VENDOR=ROOT/'.vendor/cwssim23'
if VENDOR.exists(): sys.path.insert(0,str(VENDOR))
import pyrtools
OUT=hw2.RESULTS/'optimization_v23'
CACHE=ROOT/'.cache/cwssim_v23'
FOLD_SEEDS=(20261006,20261016)
WEIGHTS=(0.,.1,.25,.5,1.)
NAMES=('compact_fullres','denoise_seed42','denoise_seed123')
BASE_COMPONENTS=hw2.RESULTS/'optimization_v13/baseline/validation_components.json'
SOURCES=['cwssim_v23.py','qa/preflight_cwssim23.py','scripts/check_round23.py','scripts/run_round23.py']
DEPS=['hw2.py','optimize_hw2.py','ensemble_hw2.py','geometry_hw2.py','multiscale_hw2.py','round3_hw2.py','round4_hw2.py','denoise_hw2.py','bottleneck_hw2.py']
CW=dict(height=3,orientations=6,window=7,sum_stabilizer=.001,reflect_pad=32,upsample='bilinear',bands=20,ae_aggregation='arithmetic_mean')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def guard():
    forbidden=(ROOT/'data/Class8/Test').resolve()
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,Path)):
            p=Path(args[0]).resolve()
            if p==forbidden or forbidden in p.parents:raise RuntimeError('Round23 forbids official Test image access.')
    sys.addaudithook(audit)

def vendor_hashes():
    return {p.relative_to(VENDOR).as_posix():sha(p) for p in sorted(VENDOR.rglob('*'))
            if p.is_file() and p.suffix in ('.py','.pyd','.dll') and '__pycache__' not in p.parts}

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    path=OUT/'input_protocol.json'
    if path.exists():
        p=v2.read(path)
        assert p['weights']==list(WEIGHTS) and p['cw']==CW and p['vendor_sha256']==vendor_hashes()
        for n,d in {**p['source_sha256'],**p['dependency_sha256']}.items():assert sha(ROOT/n)==d,n
        for n,d in p['input_cache_sha256'].items():assert sha(v2.CACHE/n)==d,n
        for n,d in p['checkpoint_sha256'].items():assert sha(hw2.RESULTS/n)==d,n
        assert sha(BASE_COMPONENTS)==p['baseline_components_sha256']
        return p
    splits=v2.read(hw2.RESULTS/'splits.json');training=splits['train_normal'][:128]
    validation=splits['validation_normal']+splits['validation_defective']
    assert len(training)==128 and len(validation)==350 and all(not x['defective'] for x in training)
    assert {x['image'] for x in splits['train_normal']}.isdisjoint(x['image'] for x in validation)
    frozen=v2.read(v4.OUT/'frozen_selection.json')
    p=dict(weights=list(WEIGHTS),cw=CW,fold_seeds=list(FOLD_SEEDS),geometry_config=frozen['config'],
        source_sha256={n:sha(ROOT/n) for n in SOURCES},dependency_sha256={n:sha(ROOT/n) for n in DEPS},
        vendor_sha256=vendor_hashes(),pyrtools_version=pyrtools.__version__,
        checkpoint_sha256=frozen['checkpoint_sha256'],baseline_components_sha256=sha(BASE_COMPONENTS),
        input_cache_sha256={n:sha(v2.CACHE/n) for n in ['images.npy','truth.npy','signed.npy','denoise_seed42.npy','denoise_seed123.npy']},
        normal_calibration_images=training,normal_image_sha256={r['image']:sha(ROOT/r['image']) for r in training},
        normalization='CW score multiplied by q99.9(baseline)/q99.9(CW), from first128 of original800 AE-fit normal images only; interior8, every4 pixels each dimension. One global scalar; neither held images nor labels estimate it.',
        fusion='(1-w)*original RMS3 residual + w*normalized mean CW-SSIM anomaly; w in [0,.1,.25,.5,1]. Threshold .06; closing3, area12, elongation1.5 and border8 fixed.',
        nested='Five outer280/70 folds; stratified inner210/70 split seed2320+outer_fold selects weight with geometry fitted on210; selected weight refit on280; outer70 evaluated once. Repeat same process with second predefined outer partition.',
        replication='Only if primary clears all gates on both partitions: repeat inner split seed23320, same images and frozen scores; this is robustness, not an independent dataset.',
        gates=dict(minimum_gain_each_partition=.003,paired_95_lower_positive=True,maximum_fit_minus_held=.10,no_more_normal_false_images=True),
        technical_references=['https://arxiv.org/abs/2208.14045','https://github.com/AndreaBiondaPolimi/Anomaly-Detection-Autoencoders-using-CW-SSIM/blob/main/Steerables/metrics_TF.py','https://pyrtools.readthedocs.io/en/latest/tutorials/03_steerable_pyramids.html'],
        adaptations='pyrtools three oriented levels plus high/low residual =20 bands for512 images, reflecting32 pixels then crop; local7x7 sums with C=.001, bilinear upsample. Original paper changes AE training loss and averages multiple pyramid heights; neither is reproduced here.',
        official_test_loaded=False,neural_weights_fixed=True,
        limitations='Same350 validation images reused across many prior rounds; nested partitions and paired image bootstrap do not remove adaptive overfitting, fold dependence or selection uncertainty. Weak elliptical masks; Train weak labels supervise geometry inside fitting folds. Not fully unsupervised.')
    hw2.write_json(path,p);return p

def pyramid(x):
    padded=np.pad(np.asarray(x,np.float64),CW['reflect_pad'],mode='reflect')
    return pyrtools.pyramids.SteerablePyramidFreq(padded,height=CW['height'],order=CW['orientations']-1,is_complex=True).pyr_coeffs

def local_cw(a,b):
    """1 minus CW-SSIM. Mean-filter K equals paper sum-filter C /49."""
    ab=a*np.conj(b)
    cross=uniform_filter(ab.real,7,mode='mirror')+1j*uniform_filter(ab.imag,7,mode='mirror')
    energy=uniform_filter(np.abs(a)**2+np.abs(b)**2,7,mode='mirror')
    k=CW['sum_stabilizer']/49.
    return np.clip(1.-(2.*np.abs(cross)+k)/(energy+k),0.,1.)

def cw_from_pyramids(a,b):
    shape=a['residual_highpass'].shape;result=np.zeros(shape,np.float64)
    assert len(a)==len(b)==20 and a.keys()==b.keys()
    for key in a:
        band=local_cw(a[key],b[key])
        if band.shape!=shape:band=cv2.resize(band,(shape[1],shape[0]),interpolation=cv2.INTER_LINEAR)
        result+=band/len(a)
    pad=CW['reflect_pad'];return result[pad:-pad,pad:-pad].astype(np.float32)

def cw_map(image,residuals):
    a=pyramid(image)
    return sum(cw_from_pyramids(a,pyramid(image+r)) for r in residuals)/len(residuals)

def base_score(residuals):return v2.score_map(ensemble.combine(*residuals),'squared',3,8)

@torch.inference_mode()
def calibration_residuals(protocol):
    target=CACHE/'normal_residuals.npy';images_path=CACHE/'normal_images.npy'
    meta=CACHE/'normal_inference.json'
    if meta.exists():
        d=v2.read(meta)
        assert sha(target)==d['residual_sha256'] and sha(images_path)==d['images_sha256']
        assert d['input_protocol_sha256']==protocol.get('scoring_cache_protocol_sha256',sha(OUT/'input_protocol.json'))
        return np.load(images_path,mmap_mode='r'),np.load(target,mmap_mode='r')
    images,_=hw2.load_arrays(protocol['normal_calibration_images'],512)
    np.save(images_path,images[:,0])
    output=np.lib.format.open_memmap(target,mode='w+',dtype=np.float32,shape=(3,len(images),512,512))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');models=v3.load_models('ensemble',device)
    reference=np.load(v2.CACHE/'images.npy',mmap_mode='r')
    residuals=[np.load(v2.CACHE/n,mmap_mode='r') for n in ['signed.npy','denoise_seed42.npy','denoise_seed123.npy']]
    errors={}
    for j,name in enumerate(NAMES):
        model=models[name]
        for parameter in model.parameters():parameter.requires_grad_(False)
        assert not model.training
        check=torch.from_numpy(np.array(reference[:4,None])).to(device)
        replay=(model(check)-check)[:,0].cpu().numpy()
        errors[name]=float(np.max(np.abs(replay-residuals[j][:4])))
        assert errors[name]<1e-6,(name,errors[name])
        for start in range(0,len(images),4):
            x=torch.from_numpy(images[start:start+4]).to(device)
            output[j,start:start+len(x)]=(model(x)-x)[:,0].cpu().numpy()
        print(dict(normal_inference=name,images=len(images),cache_replay_max_error=errors[name]),flush=True)
    output.flush();del output,models;torch.cuda.empty_cache()
    hw2.write_json(meta,dict(residual_sha256=sha(target),images_sha256=sha(images_path),frozen_cache_replay=errors,
        input_protocol_sha256=sha(OUT/'input_protocol.json'),official_test_loaded=False,eval_mode=True))
    return np.load(images_path,mmap_mode='r'),np.load(target,mmap_mode='r')

def cache_maps():
    p=prepare();meta=CACHE/'score_cache.json'
    if meta.exists():
        d=v2.read(meta);assert d['input_protocol_sha256']==p.get('scoring_cache_protocol_sha256',sha(OUT/'input_protocol.json'))
        for n,h in d['cache_sha256'].items():assert sha(CACHE/n)==h
        return d
    images,residuals=calibration_residuals(p)
    normal=np.lib.format.open_memmap(CACHE/'normal_cw.npy',mode='w+',dtype=np.float32,shape=images.shape)
    qbase=[];qcw=[];t=time.time()
    for i,x in enumerate(images):
        rs=[r[i] for r in residuals];normal[i]=cw_map(x,rs)
        qbase.append(base_score(rs)[8:-8:4,8:-8:4].ravel());qcw.append(normal[i,8:-8:4,8:-8:4].ravel())
        if i%16==0:print(dict(cw_normal=i,seconds=round(time.time()-t,1)),flush=True)
    normal.flush();qb=float(np.quantile(np.concatenate(qbase),.999));qc=float(np.quantile(np.concatenate(qcw),.999))
    assert qb>0 and qc>0;normalizer=qb/qc
    x=np.load(v2.CACHE/'images.npy',mmap_mode='r')
    rs=[np.load(v2.CACHE/n,mmap_mode='r') for n in ['signed.npy','denoise_seed42.npy','denoise_seed123.npy']]
    output=np.lib.format.open_memmap(CACHE/'validation_cw.npy',mode='w+',dtype=np.float32,shape=x.shape)
    for i,image in enumerate(x):
        output[i]=cw_map(image,[r[i] for r in rs])
        if i%25==0:print(dict(cw_validation=i,seconds=round(time.time()-t,1)),flush=True)
    output.flush()
    d=dict(normalizer=normalizer,normal_baseline_q999=qb,normal_cw_q999=qc,normal_images=128,validation_images=350,
        cache_sha256={n:sha(CACHE/n) for n in ['normal_images.npy','normal_residuals.npy','normal_cw.npy','validation_cw.npy']},
        input_protocol_sha256=sha(OUT/'input_protocol.json'),seconds=time.time()-t,official_test_loaded=False)
    hw2.write_json(meta,d);hw2.write_json(OUT/'score_cache.json',d);return d

def enrich(score,signed):
    found=v2.extract_components(score,.06)
    for c in found:
        c['curve_features']=geom.curve_features(score,c);c['multiscale']=multi.feature_block(score,c)
        c['polarity']=multi.polarity_features(signed,c)
    return found

def fused_score(residuals,cw,normalizer,weight):
    base=base_score(residuals)
    if weight==0:return base
    score=(1.-weight)*base+weight*normalizer*cw
    score[:8]=score[-8:]=0;score[:,:8]=score[:,-8:]=0
    return score

def extract():
    p=prepare();d=cache_maps();labels=v2.read(BASE_COMPONENTS)
    rs=[np.load(v2.CACHE/n,mmap_mode='r') for n in ['signed.npy','denoise_seed42.npy','denoise_seed123.npy']]
    cw=np.load(CACHE/'validation_cw.npy',mmap_mode='r');truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r')
    for j,w in enumerate(WEIGHTS):
        path=OUT/f'components_{j}.json'
        if path.exists():continue
        entries=[];raw=[]
        for i,old in enumerate(labels):
            residuals=[r[i] for r in rs];score=fused_score(residuals,cw[i],d['normalizer'],w)
            found=enrich(score,(residuals[1]+residuals[2])/2.)
            entry=dict(image=old['image'],defective=old['defective'],components=[{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in c.items()} for c in found])
            if 'label_geometry' in old:
                entry['label_geometry']=old['label_geometry']
                if found:entry['diagnostic_nearest_component']=int(np.argmin([np.linalg.norm(c['center']-np.asarray(old['label_geometry']['center'])) for c in found]))
            entries.append(entry);raw.append(v2.direct_metrics(score>=.06,truth[i]).tolist())
        if w==0:assert entries==labels,'Identity components must exactly preserve baseline.'
        hw2.write_json(path,entries);hw2.write_json(OUT/f'raw_{j}.json',dict(counts=raw,pixel_metrics=hw2.confusion_metrics(*np.sum(raw,0))))
        print(dict(extracted_weight=w,components=sum(len(e['components']) for e in entries)),flush=True)
    hw2.write_json(OUT/'component_manifest.json',dict(input_protocol_sha256=sha(OUT/'input_protocol.json'),
        score_cache_sha256=sha(CACHE/'score_cache.json'),components_sha256={f'components_{j}.json':sha(OUT/f'components_{j}.json') for j in range(len(WEIGHTS))}))

def counts(entries,truth,indices,models,config):
    return np.array([v2.direct_metrics(multi.predict({'components':entries[i]['components']},models,config),truth[i]) for i in indices])

class ConstantFilter:
    """Degenerate fitting-fold class prior, with explicit two-column output."""
    def __init__(self,value):self.value=int(value)
    def predict_proba(self,x):return np.tile([1-self.value,self.value],(len(x),1)).astype(float)

def fit_models(entries,indices,config):
    classes=[]
    for i in indices:
        e=entries[i]
        for j,c in enumerate(e['components']):
            if multi.eligible(c):
                classes.append(int(j==e.get('diagnostic_nearest_component') and np.linalg.norm(np.asarray(c['center'])-e['label_geometry']['center'])<=10))
    unique=np.unique(classes)
    if config.get('filter',False) and len(unique)==1:
        regressor,_,pose=multi.fit(entries,indices,dict(config,filter=False))
        return regressor,ConstantFilter(unique[0]),pose
    return multi.fit(entries,indices,config)

def export_models(models):
    return [dict(kind='constant_filter',value=m.value) if isinstance(m,ConstantFilter)
            else v4.export(m,'classifier' if k==1 else 'regression') for k,m in enumerate(models)]

def restore_models(specs):
    return tuple(ConstantFilter(s['value']) if s is not None and s['kind']=='constant_filter'
                 else v4.FrozenEstimator(s) if s is not None else None for s in specs)

def validate(fs,inner_seed):
    p=prepare();path=OUT/f'validation_{fs}_{inner_seed}.json'
    if path.exists():return v2.read(path)
    entries=[v2.read(OUT/f'components_{j}.json') for j in range(5)]
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r');labels=np.array([e['defective'] for e in entries[0]])
    config=p['geometry_config'];report=dict(fold_seed=fs,inner_seed=inner_seed,folds=[],input_protocol_sha256=sha(OUT/'input_protocol.json'),official_test_loaded=False)
    for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=fs).split(entries[0],labels)):
        a,b=train_test_split(fit,test_size=.25,stratify=labels[fit],random_state=inner_seed+fold)
        history=[]
        for j,w in enumerate(WEIGHTS):
            models=fit_models(entries[j],a,config);c=counts(entries[j],truth,b,models,config)
            history.append(dict(candidate_index=j,weight=w,inner_f1=hw2.confusion_metrics(*c.sum(0))['f1'],inner_counts=c.tolist(),
                models=export_models(models)))
        selected=max(history,key=lambda r:r['inner_f1'])['candidate_index']
        rows=[]
        # All fixed arms are reported descriptively; only inner-selected primary determines adoption.
        for j in range(5):
            models=fit_models(entries[j],fit,config);hc=counts(entries[j],truth,held,models,config);fc=counts(entries[j],truth,fit,models,config)
            rows.append(dict(candidate_index=j,weight=WEIGHTS[j],held_out_counts=hc.tolist(),fitting_counts=fc.tolist(),
                held_out=hw2.confusion_metrics(*hc.sum(0)),fitting=hw2.confusion_metrics(*fc.sum(0)),
                models=export_models(models)))
        report['folds'].append(dict(fold=fold,fitting_indices=fit.tolist(),held_out_indices=held.tolist(),inner_fitting_indices=a.tolist(),inner_validation_indices=b.tolist(),inner_history=history,selected_index=selected,candidates=rows))
        print(dict(fold_seed=fs,inner_seed=inner_seed,fold=fold,selected_weight=WEIGHTS[selected],baseline=rows[0]['held_out']['f1'],primary=rows[selected]['held_out']['f1']),flush=True)
        hw2.write_json(OUT/f'progress_{fs}_{inner_seed}.json',report)
    hw2.write_json(path,report);return report

def paired(a,b):
    rng=np.random.default_rng(51);diff=[]
    for _ in range(2000):
        ix=rng.integers(350,size=350)
        diff.append(hw2.confusion_metrics(*b[ix].sum(0))['f1']-hw2.confusion_metrics(*a[ix].sum(0))['f1'])
    return np.quantile(diff,[.025,.975]).tolist()

def summarize(inner_seed):
    summaries=[]
    for fs in FOLD_SEEDS:
        r=v2.read(OUT/f'validation_{fs}_{inner_seed}.json');baseline=np.zeros((350,4),np.int64)
        for f in r['folds']:baseline[f['held_out_indices']]=f['candidates'][0]['held_out_counts']
        for arm in ['primary',*range(5)]:
            c=np.zeros_like(baseline);gaps=[];selected=[]
            for f in r['folds']:
                j=f['selected_index'] if arm=='primary' else arm;row=f['candidates'][j]
                c[f['held_out_indices']]=row['held_out_counts'];gaps.append(row['fitting']['f1']-row['held_out']['f1']);selected.append(WEIGHTS[j])
            metric=hw2.confusion_metrics(*c.sum(0));bm=hw2.confusion_metrics(*baseline.sum(0))
            summaries.append(dict(arm=str(arm),fold_seed=fs,inner_seed=inner_seed,held_out=metric,baseline_f1=bm['f1'],difference=metric['f1']-bm['f1'],paired_95=paired(baseline,c),maximum_fit_minus_held=max(gaps),selected_weights=selected,normal_false_images=int(np.sum(c[:200,1]>0)),baseline_normal_false_images=int(np.sum(baseline[:200,1]>0))))
    return summaries

def gate(inner_seed):
    rows=summarize(inner_seed);primary=[r for r in rows if r['arm']=='primary']
    return all(r['difference']>.003 and r['paired_95'][0]>0 and r['maximum_fit_minus_held']<.10 and r['normal_false_images']<=r['baseline_normal_false_images'] for r in primary),rows

def run():
    guard();prepare();cache_maps();extract()
    for fs in FOLD_SEEDS:validate(fs,2320)
    repeat,rows=gate(2320)
    hw2.write_json(OUT/'repeat_gate.json',dict(repeat_inner_split=repeat,rows=rows))
    if repeat:
        for fs in FOLD_SEEDS:validate(fs,23320)
    print(dict(first_gate=repeat,primary=[r for r in rows if r['arm']=='primary']),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare','run']);args=parser.parse_args()
    with threadpool_limits(2):
        guard()
        if args.command=='prepare':prepare()
        else:run()

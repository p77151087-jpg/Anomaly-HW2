"""Standalone delivery runtime for the adopted Class8 model.

Inference accepts only images. Labels enter fitting and metric calculation.
Default Notebook execution uses bundled Train examples; Test is opt-in.
"""
from __future__ import annotations
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import hw2,denoise_hw2 as dae,optimize_hw2 as opt,ensemble_hw2 as ens
import geometry_hw2 as geom,multiscale_hw2 as multi,round3_hw2 as v3,round4_hw2 as v4
ROOT=Path(__file__).resolve().parent

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def load_frozen(device=None):
    hw2.seed_everything(42)
    device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    frozen=read(ROOT/'results/optimization_v4/frozen_selection.json')
    for name,digest in frozen['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    for name,digest in frozen['checkpoint_sha256'].items():
        assert hashlib.sha256((ROOT/'results'/name).read_bytes()).hexdigest()==digest,name
    models=v3.load_models('ensemble',device)
    return models,v4.restore(frozen['models']),frozen['config'],device

@torch.inference_mode()
def predict_batch(images,networks,geometry,config,device):
    """N x1 x512 x512 float32 images; no paths, masks or labels."""
    x=torch.from_numpy(np.array(images,np.float32,copy=True)).to(device)
    residuals=[(networks[name](x)-x)[:,0].cpu().numpy() for name in ['compact_fullres','denoise_seed42','denoise_seed123']]
    return np.stack([v4.predict(*(r[i] for r in residuals),geometry,config) for i in range(len(x))])

def compute_entries(records,networks,device):
    """Train-only weak geometry labels; fixed extraction settings."""
    entries=[]
    for start in range(0,len(records),4):
        rows=records[start:start+4];images,truth=hw2.load_arrays(rows,512,masks=True)
        with torch.inference_mode():
            x=torch.from_numpy(images).to(device)
            residuals=[(networks[n](x)-x)[:,0].cpu().numpy() for n in ['compact_fullres','denoise_seed42','denoise_seed123']]
        for j,row in enumerate(rows):
            score=opt.score_map(ens.combine(*(r[j] for r in residuals)),'squared',3,8)
            found=opt.extract_components(score,.06);signed=(residuals[1][j]+residuals[2][j])/2
            for c in found:
                c['curve_features']=geom.curve_features(score,c);c['multiscale']=multi.feature_block(score,c);c['polarity']=multi.polarity_features(signed,c)
            serial=[{k:value.tolist() if isinstance(value,np.ndarray) else value for k,value in c.items()} for c in found]
            e=dict(image=row['image'],defective=row['defective'],components=serial)
            if row['defective']:
                center,axes,vectors=geom.region_moments(truth[j]);e['label_geometry']=dict(center=center.tolist(),axes=axes.tolist(),vectors=vectors.tolist())
                if found:e['diagnostic_nearest_component']=int(np.argmin([np.linalg.norm(np.asarray(c['center'])-center) for c in found]))
            entries.append(e)
    return entries

def train_adopted(all_ablations=False):
    """Run in a fresh training workspace. No Test predictions or parameter search."""
    names=None if all_ablations else ['compact_fullres']
    hw2.train(names)
    for seed in [42,123]:dae.train(seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');networks=v3.load_models('ensemble',device)
    splits=read(hw2.RESULTS/'splits.json');records=splits['validation_normal']+splits['validation_defective']
    entries=compute_entries(records,networks,device);configuration=read(ROOT/'delivery/fixed_config.json')
    models=multi.fit(entries,np.arange(len(entries)),configuration)
    specifications=[v4.export(model,'classifier' if i==1 else 'regression') for i,model in enumerate(models)]
    hw2.write_json(hw2.RESULTS/'retrained_fixed_geometry.json',dict(config=configuration,models=specifications,fit_images=len(entries),official_test_evaluated=False,
        disclosure='Geometry and filter use350 Train weak-label calibration images; network weights use800 normal Train images. Configuration fixed from original delivery.'))
    hw2.write_json(hw2.RESULTS/'retrained_components.json',entries)
    print('Training completed. Fixed geometry fitted; no Test evaluated.')

def fit_only_cross_validation(seed=20261006):
    """Fixed configuration; image-grouped5fold evaluation after optional retraining."""
    from sklearn.model_selection import StratifiedKFold
    entries=read(hw2.RESULTS/'retrained_components.json');cfg=read(ROOT/'delivery/fixed_config.json')
    splits=read(hw2.RESULTS/'splits.json');records=splits['validation_normal']+splits['validation_defective'];labels=np.array([r['defective'] for r in records])
    _,truth=hw2.load_arrays(records,512,masks=True);counts=np.zeros(4,np.int64);folds=[]
    for fit,held in StratifiedKFold(5,shuffle=True,random_state=seed).split(entries,labels):
        models=multi.fit(entries,fit,cfg);current=multi.metrics(entries,truth,held,models,cfg);counts+=current
        folds.append(dict(fit=fit.tolist(),held=held.tolist(),metrics=hw2.confusion_metrics(*current)))
    return dict(seed=seed,out_of_fold=hw2.confusion_metrics(*counts),folds=folds,
        limitation='Same historically reused Train validation pool; this fixed-config check is not new independent validation.')

@torch.inference_mode()
def evaluate_records(records,networks,geometry,config,device):
    counts=np.zeros(4,np.int64);per_image=[];square={k:0. for k in networks};absolute=square.copy();pixels=0
    for start in range(0,len(records),4):
        rows=records[start:start+4];images,truth=hw2.load_arrays(rows,512,masks=True);x=torch.from_numpy(images).to(device)
        residuals=[]
        for name,model in networks.items():
            error=(model(x)-x)[:,0].cpu().numpy();residuals.append(error);square[name]+=float(np.square(error,dtype=np.float64).sum());absolute[name]+=float(np.abs(error).sum(dtype=np.float64))
        pixels+=len(rows)*512*512
        for j,row in enumerate(rows):
            mask=v4.predict(*(e[j] for e in residuals),geometry,config);value=opt.direct_metrics(mask,truth[j]);counts+=value
            per_image.append(dict(image=row['image'],counts=value.tolist()))
    return dict(images=len(records),pixel_metrics=hw2.confusion_metrics(*counts),reconstruction_each_model={n:dict(mse=square[n]/pixels,mae=absolute[n]/pixels) for n in networks},per_image=per_image)

def evaluate_official_test(retrained=False):
    if retrained:
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');networks=v3.load_models('ensemble',device)
        frozen=read(hw2.RESULTS/'retrained_fixed_geometry.json');geometry=v4.restore(frozen['models']);cfg=frozen['config']
    else:networks,geometry,cfg,device=load_frozen()
    records=read(hw2.RESULTS/'splits.json')['test']
    result=evaluate_records(records,networks,geometry,cfg,device)
    # Original measured evidence is never overwritten.
    target=hw2.RESULTS/('notebook_recomputed_test_retrained.json' if retrained else 'notebook_recomputed_test.json')
    if target.exists():raise FileExistsError('Preserve or rename the prior recomputation before running again.')
    hw2.write_json(target,result);print(json.dumps(result['pixel_metrics'],indent=2));return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['train','cross-validate','evaluate-test']);parser.add_argument('--all-ablations',action='store_true');parser.add_argument('--retrained',action='store_true');args=parser.parse_args()
    if args.command=='train':train_adopted(args.all_ablations)
    elif args.command=='cross-validate':
        for seed in [20261006,20261016]:
            value=fit_only_cross_validation(seed);hw2.write_json(hw2.RESULTS/f'retrained_cv_{seed}.json',value);print(value['out_of_fold'])
    else:evaluate_official_test(args.retrained)

"""Training-only memorization and crop-resolution diagnostics; never Test."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import torch
from scipy.ndimage import map_coordinates
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import roi_hw2 as roi

OUT=hw2.RESULTS/'optimization_v7'


def run(epochs=1000):
    OUT.mkdir(parents=True,exist_ok=True)
    entries,manifest,data,truth=roi.load()
    rng=np.random.default_rng(20261007)
    positive=np.array([i for i,e in enumerate(entries) if e['defective']])
    selected=np.sort(rng.choice(positive,20,replace=False))
    config={**roi.DEFAULT,'epochs':epochs,'dropout':0.,'weight_decay':0.,'augmentation':False}
    model,history,_=roi.train_head(data,manifest,selected,config,701)
    device=next(model.parameters()).device
    ix=roi.patch_indices(manifest,selected)
    outputs=roi.predict_parameters(model,data,ix,device)
    total=np.zeros(4,np.int64)
    for value,p in zip(outputs,ix):
        m=manifest[p];i=m['image_index']
        total+=v2.direct_metrics(roi.prediction({'components':entries[i]['components']},[value],[m['component_index']]),truth[i])
    torch.save({'state_dict':model.cpu().state_dict(),'config':config,'selected_images':selected.tolist()},OUT/'memorization.pt')
    metrics=hw2.confusion_metrics(*total)
    geometry=[];violations={'axis_below_min':0,'axis_above_max':0,'center_limit':0,'angle_limit':0}
    for m in manifest:
        if not m['matched']:continue
        e=entries[m['image_index']];c=e['components'][m['component_index']]
        target=np.asarray(multi.target(e,c));scale=max(c['axes'][1],1.)
        geometry.append((m,target,scale))
        violations['axis_below_min']+=int(np.any(target[:2]<[1.,4.]))
        violations['axis_above_max']+=int(np.any(target[:2]>[80.,120.]))
        violations['center_limit']+=int(np.any(np.abs(target[2:4]/scale)>.4))
        violations['angle_limit']+=int(abs(target[4])>.7)
    # Round trip known masks through each crop grid; diagnostic uses Train answers.
    sampling=[]
    for size in (96,192,256):
        total=np.zeros(4,np.int64);missing=0
        for m,target,scale in geometry:
            i=m['image_index'];c=entries[i]['components'][m['component_index']]
            t=np.linspace(-roi.EXTENT,roi.EXTENT,size,dtype=np.float32)
            v,u=np.meshgrid(t,t,indexing='ij')
            coords=np.asarray(c['center'])[:,None,None]+np.einsum('ab,bhw->ahw',c['vectors'],np.stack([v,u]))*scale
            sampled=map_coordinates(truth[i].astype(np.float32),coords,order=1,mode='constant')
            missing+=int(not np.any(sampled>.5))
            # Evaluate only around the label for speed; all omitted pixels are negative.
            points=np.argwhere(truth[i]);lo=np.maximum(points.min(0)-8,0);hi=np.minimum(points.max(0)+9,512)
            yy,xx=np.mgrid[lo[0]:hi[0],lo[1]:hi[1]]
            local=(np.stack([yy,xx],-1)-c['center'])@np.asarray(c['vectors'])/scale
            back=map_coordinates(sampled,((local+roi.EXTENT)*(size-1)/(2*roi.EXTENT)).transpose(2,0,1),order=1,mode='constant')>.5
            predicted=np.zeros((512,512),bool);predicted[lo[0]:hi[0],lo[1]:hi[1]]=back
            total+=v2.direct_metrics(predicted,truth[i])
        sampling.append({'size':size,'roundtrip_pixel_metrics':hw2.confusion_metrics(*total),'masks_lost_at_half_threshold':missing})
    result={'official_test_loaded':False,'training_only_not_generalization':True,'selected_images':selected.tolist(),
            'config':config,'history':history,'memorized_pixel_metrics':metrics,'geometry_limit_violations':violations,
            'crop_roundtrip':sampling,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'interpretation':'Memorization and answer-based roundtrip are diagnostics, not deployable or held-out scores.'}
    hw2.write_json(OUT/'diagnosis.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('history','selected_images')},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=1000)
    run(p.parse_args().epochs)

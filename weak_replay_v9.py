"""Replay the current round-eight corpus without a machine-specific crop count.

The local measured run used weak_synthetic_v9.prepare. This equivalent replay
entry point permits different acceptance counts after independent AE retraining;
every crop must still equal its own round-eight reference bit for bit.
"""
import json
import numpy as np
from scipy.ndimage import map_coordinates
import torch
from threadpoolctl import threadpool_limits
import hw2
import optimize_hw2 as v2
import round3_hw2 as v3
import ensemble_hw2 as ensemble
import geometry_hw2 as geom
import multiscale_hw2 as multi
import synthetic_v8 as precise
from weak_synthetic_v9 import OUT,PRETRAIN


def prepare():
    hw2.seed_everything(808);OUT.mkdir(parents=True,exist_ok=True)
    records=v2.read(hw2.RESULTS/'splits.json')['train_normal']
    assert len(records)==800 and all(not r['defective'] and '/Train/' in r['image'].replace('\\','/') for r in records)
    original=v2.read(precise.OUT/'synthetic_manifest.json')
    x=np.load(precise.CACHE/'patches.npy',mmap_mode='r')
    y=np.load(precise.CACHE/'masks.npy',mmap_mode='r')
    assert len(x)==len(y)==len(original)
    backgrounds,_=hw2.load_arrays(records,512)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    networks=v3.load_models('ensemble',device)
    generator=torch.Generator(device=device).manual_seed(808)
    metadata=[];cursor=0;attempted=rejected=0
    def accept(patch,mask,c,i,variant):
        nonlocal cursor
        row=original[cursor]
        assert row['background_index']==int(i) and row['variant']==variant
        assert np.array_equal(patch,x[cursor]),('changed crop',cursor)
        assert np.array_equal(mask,y[cursor]),('changed precise target',cursor)
        metadata.append({**row,'component':{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in c.items()}})
        cursor+=1
    for start in range(0,len(records),4):
        indices=np.arange(start,min(start+4,len(records)))
        clean=torch.from_numpy(backgrounds[indices]).to(device)
        clean_residual=precise.residuals(networks,clean)
        for variant in range(2):
            noisy,support,parameters=precise.synthesize(clean,generator)
            noisy_residual=precise.residuals(networks,noisy)
            image=noisy[:,0].cpu().numpy();mask=support.cpu().numpy()
            for j,i in enumerate(indices):
                attempted+=1;r={k:v[j] for k,v in noisy_residual.items()}
                score=v2.score_map(ensemble.combine(*[r[k] for k in ('compact_fullres','denoise_seed42','denoise_seed123')]),'squared',3,8)
                components=[c for c in v2.extract_components(score,.06) if multi.eligible(c)]
                if not components:rejected+=1;continue
                c=min(components,key=lambda c:np.linalg.norm(c['center']-parameters[j,:2]))
                if np.linalg.norm(c['center']-parameters[j,:2])>max(20,c['axes'][1]):rejected+=1;continue
                patch,coords=precise.channels(image[j],r,c)
                target=map_coordinates(mask[j].astype(np.float32),coords,order=1,mode='constant')
                if target.sum()<2:rejected+=1;continue
                assert original[cursor]['parameters']==parameters[j].tolist()
                c['curve_features']=geom.curve_features(score,c)
                c['polarity']=multi.polarity_features((r['denoise_seed42']+r['denoise_seed123'])/2,c)
                accept(patch,target,c,i,variant)
                if variant==0 and i%4==0:
                    patch,_=precise.channels(backgrounds[i,0],{k:v[j] for k,v in clean_residual.items()},c)
                    accept(patch,np.zeros((192,192),np.float32),c,i,-1)
        if start%80==0:print(json.dumps({'replayed_backgrounds':start+len(indices),'verified_crops':cursor}),flush=True)
    assert cursor==len(original)
    hw2.write_json(OUT/'synthetic_geometry.json',metadata)
    hw2.write_json(OUT/'input_protocol.json',{'created_at':v3.now(),'source_sha256':precise.sha(__file__),
        'round8_generator_sha256':precise.sha(hw2.ROOT/'synthetic_v8.py'),
        'round8_manifest_sha256':precise.sha(precise.OUT/'synthetic_manifest.json'),
        'geometry_sha256':precise.sha(OUT/'synthetic_geometry.json'),
        'round8_patch_sha256':precise.sha(precise.CACHE/'patches.npy'),
        'round8_precise_mask_sha256':precise.sha(precise.CACHE/'masks.npy'),
        'attempted':attempted,'rejected':rejected,'verified_identical_crops':cursor,
        'real_defect_masks_loaded':False,'official_test_loaded':False,
        'rule':'Fit the fixed round-four BASE geometry mapper only on permitted real Train fitting indices; render its predicted ellipse in each synthetic crop. Negative crops stay zero. Each inner/outer stage has its own rule and encoder.',
        'pretrain_config':PRETRAIN,
        'adoption_rule':'Both image splits: exceed fixed BASE by >0.003, paired bootstrap lower bound >0, maximum fold fitting-minus-held F1 <0.10; also exceed matched precise-pretraining control with paired lower bound >0.',
        'limitations':'Teacher-generated proxy ellipses inherit geometry bias. This does not recover the official annotation process; it introduces real weak-label supervision during pretraining. Synthetic background holdout was used by the existing AEs.'})


if __name__=='__main__':
    with threadpool_limits(limits=4):prepare()

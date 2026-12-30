"""Fold-only weak ellipse targets on the frozen round-eight synthetic corpus.

The existing supervised geometry teacher supplies proxy ellipses, not official
synthetic annotations. Its fit is restricted separately to inner and outer fits.
This tests target alignment; it is not a reproduction of DRAEM.
"""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
from scipy.ndimage import map_coordinates
import torch
from torch import nn
from threadpoolctl import threadpool_limits
import hw2
import optimize_hw2 as v2
import round3_hw2 as v3
import round4_hw2 as v4
import ensemble_hw2 as ensemble
import geometry_hw2 as geom
import multiscale_hw2 as multi
import bottleneck_hw2 as diag
import roi_hw2 as roi
import roi_residual_hw2 as old
import synthetic_v8 as precise

OUT=hw2.RESULTS/'optimization_v9'
PRETRAIN=dict(precise.PRETRAIN)


def prepare():
    """Replay frozen generator, verify every crop, add input-only geometry."""
    hw2.seed_everything(808);OUT.mkdir(parents=True,exist_ok=True)
    records=v2.read(hw2.RESULTS/'splits.json')['train_normal']
    original=v2.read(precise.OUT/'synthetic_manifest.json')
    x=np.load(precise.CACHE/'patches.npy',mmap_mode='r')
    y=np.load(precise.CACHE/'masks.npy',mmap_mode='r')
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
    assert cursor==len(original)==1697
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


def policy(entries,indices):
    """Remove all other entries before calling the existing fitting routine."""
    permitted=set(map(int,indices))
    restricted=[e if i in permitted else {'components':[]} for i,e in enumerate(entries)]
    return multi.fit(restricted,sorted(permitted),diag.BASE)


def targets(metadata,models):
    # Exactly the teacher parameterization used by the real width-correction head.
    fake=[{'components':[m['component']]} for m in metadata]
    manifest=[{'image_index':i,'component_index':0} for i in range(len(metadata))]
    parameters=old.teacher_parameters(fake,manifest,models)
    result=np.empty((len(metadata),192,192),np.float32)
    for start in range(0,len(metadata),64):
        result[start:start+64]=(roi.ellipse_logits(torch.from_numpy(parameters[start:start+64]),192)>0).numpy()
    for i,m in enumerate(metadata):
        if m['normal']:result[i]=0
    assert np.isfinite(result).all()
    return result,parameters


@torch.inference_mode()
def metrics(model,x,y,indices,device):
    row=precise.metrics(model,x,y,indices,device)
    row['proxy_synthetic_pixel_f1']=row.pop('precise_synthetic_pixel_f1')
    return row


def pretrain(entries,indices,directory,stage):
    directory.mkdir(parents=True,exist_ok=True)
    checkpoint=directory/f'{stage}_encoder.pt';summary=directory/f'{stage}_pretraining.json'
    expected=sorted(map(int,indices))
    if summary.exists():
        report=v2.read(summary)
        assert report['real_fitting_indices']==expected and report['source_sha256']==precise.sha(__file__)
        assert report['checkpoint_sha256']==precise.sha(checkpoint)
        return checkpoint
    models=policy(entries,indices)
    metadata=v2.read(OUT/'synthetic_geometry.json')
    y,parameters=targets(metadata,models)
    x=np.load(precise.CACHE/'patches.npy',mmap_mode='r')
    fitting=np.array([i for i,m in enumerate(metadata) if not m['synthetic_validation']])
    held=np.array([i for i,m in enumerate(metadata) if m['synthetic_validation']])
    spec=[v4.export(m,'classifier' if i==1 else 'regression') for i,m in enumerate(models)]
    hw2.write_json(directory/f'{stage}_rule.json',{'real_fitting_indices':expected,'config':diag.BASE,'models':spec})
    hw2.seed_everything(PRETRAIN['seed']);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=precise.Segmenter().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=PRETRAIN['learning_rate'],weight_decay=PRETRAIN['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,PRETRAIN['epochs'],eta_min=5e-5)
    rng=np.random.default_rng(PRETRAIN['seed']);best=-1.;best_epoch=0;stale=0;history=[]
    for epoch in range(1,PRETRAIN['epochs']+1):
        model.train();order=rng.permutation(fitting);total=0.;started=time.time()
        for start in range(0,len(order),PRETRAIN['batch_size']):
            current=order[start:start+PRETRAIN['batch_size']]
            a=torch.tensor(x[current],device=device);b=torch.tensor(y[current],device=device)
            a,b=roi.augment(a,b);objective=precise.loss(model(a),b)
            optimizer.zero_grad(set_to_none=True);objective.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            total+=float(objective.detach())*len(current)
        scheduler.step();val=metrics(model,x,y,held,device)
        history.append({'epoch':epoch,'fitting_objective':total/len(fitting),'validation':val,'seconds':time.time()-started})
        if val['proxy_synthetic_pixel_f1']>best:
            best=val['proxy_synthetic_pixel_f1'];best_epoch=epoch;stale=0
            torch.save({'encoder_state':model.encoder.state_dict(),'segmenter_state':model.state_dict(),
                'epoch':epoch,'config':PRETRAIN,'real_fitting_indices':expected},checkpoint)
        else:stale+=1
        if epoch%10==0:print(json.dumps({'pretraining':str(directory.name)+'/'+stage,'epoch':epoch,'proxy_f1':val['proxy_synthetic_pixel_f1']}),flush=True)
        if stale>=PRETRAIN['patience']:break
    state=torch.load(checkpoint,map_location=device,weights_only=True);model.load_state_dict(state['segmenter_state'])
    report={'real_fitting_indices':expected,'stage':stage,'config':PRETRAIN,'best_epoch':best_epoch,
        'fitting':metrics(model,x,y,fitting,device),'validation':metrics(model,x,y,held,device),
        'history':history,'source_sha256':precise.sha(__file__),'checkpoint_sha256':precise.sha(checkpoint),
        'rule_sha256':precise.sha(directory/f'{stage}_rule.json'),
        'synthetic_geometry_sha256':precise.sha(OUT/'synthetic_geometry.json'),
        'official_test_loaded':False,'interpretation':'F1 measures proxy synthetic ellipses. It is not official DAGM performance.'}
    hw2.write_json(summary,report)
    if not (OUT/'synthetic_examples.npz').exists():
        positive=[i for i,m in enumerate(metadata) if not m['normal']][:4]
        precise_masks=np.load(precise.CACHE/'masks.npy',mmap_mode='r')
        np.savez_compressed(OUT/'synthetic_examples.npz',patches=x[positive],precise_masks=precise_masks[positive],
            proxy_masks=y[positive],parameters=parameters[positive],real_fitting_indices=np.array(expected))
    del model;torch.cuda.empty_cache()
    return checkpoint


if __name__=='__main__':
    with threadpool_limits(limits=4):prepare()

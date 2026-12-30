"""Synthetic crack segmentation pretraining over fixed, normal-trained AEs.

The precise synthetic support supervises an encoder. Real DAGM weak ellipses
are never used here; their mapping is learned only in fitting folds later.
This is a custom transfer experiment, not a reproduction of DRAEM.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates,gaussian_filter
import torch
from torch import nn
from torch.nn import functional as F
import hw2
import optimize_hw2 as v2
import round3_hw2 as v3
import ensemble_hw2 as ensemble
import multiscale_hw2 as multi
import roi_hw2 as roi
import refine_v7 as previous

OUT=hw2.RESULTS/'optimization_v8'
CACHE=hw2.ROOT/'.cache/synthetic_v8'
SIZE=192
PRETRAIN=dict(seed=808,epochs=40,batch_size=32,learning_rate=.001,weight_decay=.0001,patience=10)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def synthesize(x,generator):
    """Unipolar and paired bright/dark curved strokes with known support."""
    n,_,h,w=x.shape;rand=lambda shape:torch.rand(shape,device=x.device,generator=generator)
    yy,xx=torch.meshgrid(torch.arange(h,device=x.device),torch.arange(w,device=x.device),indexing='ij')
    yy,xx=yy[None,None],xx[None,None]
    angle=rand((n,1,1,1))*2*np.pi
    cy,cx=(.2+.6*rand((n,1,1,1)))*h,(.2+.6*rand((n,1,1,1)))*w
    u=(xx-cx)*torch.cos(angle)+(yy-cy)*torch.sin(angle)
    v=-(xx-cx)*torch.sin(angle)+(yy-cy)*torch.cos(angle)
    length=8+52*rand((n,1,1,1));bend=(rand((n,1,1,1))-.5)*24
    sigma=.45+1.7*rand((n,1,1,1));separation=.6+2.6*rand((n,1,1,1))
    envelope=torch.exp(-.5*(u.abs()/length)**8)
    centerline=bend*(u/length)**2+(rand((n,1,1,1))-.5)*2*(u/length)**3
    first=torch.exp(-.5*((v-centerline)/sigma)**2)*envelope
    second=torch.exp(-.5*((v-centerline-separation)/sigma)**2)*envelope
    bipolar=rand((n,1,1,1))<.5
    amplitude=.12+.55*rand((n,1,1,1));sign=torch.where(rand((n,1,1,1))<.5,-1.,1.)
    field=torch.where(bipolar,first-.8*second,first)*amplitude*sign
    noisy=(x+field).clamp(0,1)
    # Support is derived from the actual pixel change, including saturation.
    support=(noisy-x).abs()>.015
    params=torch.cat([cy.flatten()[:,None],cx.flatten()[:,None],length.flatten()[:,None],
                      bend.flatten()[:,None],sigma.flatten()[:,None],bipolar.flatten()[:,None]],1)
    return noisy,support[:,0],params.cpu().numpy()


@torch.inference_mode()
def residuals(networks,x):
    result={}
    for name,model in networks.items():result[name]=(model(x)-x).squeeze(1).cpu().numpy()
    return result


def channels(image,residual,c):
    center,vectors=np.asarray(c['center']),np.asarray(c['vectors']);scale=max(c['axes'][1],1.)
    t=np.linspace(-roi.EXTENT,roi.EXTENT,SIZE,dtype=np.float32)
    v,u=np.meshgrid(t,t,indexing='ij')
    coords=center[:,None,None]+np.einsum('ab,bhw->ahw',vectors,np.stack([v,u]))*scale
    original,a,b=(residual[k] for k in ('compact_fullres','denoise_seed42','denoise_seed123'))
    sources=[image-gaussian_filter(image,3),original,(a+b)/2,ensemble.combine(original,a,b)]
    patch=np.stack([map_coordinates(z,coords,order=1,mode='reflect') for z in sources])
    return (patch*np.array([6.,4.,5.,6.],np.float32)[:,None,None]).astype(np.float32),coords


def prepare():
    hw2.seed_everything(808);OUT.mkdir(parents=True,exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    records=v2.read(hw2.RESULTS/'splits.json')['train_normal']
    assert len(records)==800 and all(not r['defective'] and '/Train/' in r['image'].replace('\\','/') for r in records)
    rng=np.random.default_rng(808);order=rng.permutation(len(records));held=set(order[:80].tolist())
    backgrounds,_=hw2.load_arrays(records,512)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');networks=v3.load_models('ensemble',device)
    generator=torch.Generator(device=device).manual_seed(808)
    patches=[];masks=[];manifest=[];attempted=0;rejected=0;examples=[]
    for start in range(0,len(records),4):
        indices=np.arange(start,min(start+4,len(records)))
        clean=torch.from_numpy(backgrounds[indices]).to(device)
        clean_residual=residuals(networks,clean)
        for variant in range(2):
            noisy,support,parameters=synthesize(clean,generator)
            noisy_residual=residuals(networks,noisy);image=noisy[:,0].cpu().numpy();mask=support.cpu().numpy()
            for j,i in enumerate(indices):
                attempted+=1
                r={k:v[j] for k,v in noisy_residual.items()}
                score=v2.score_map(ensemble.combine(*[r[k] for k in ('compact_fullres','denoise_seed42','denoise_seed123')]),'squared',3,8)
                components=[c for c in v2.extract_components(score,.06) if multi.eligible(c)]
                if not components:rejected+=1;continue
                # Known synthetic location chooses a crop only for this training corpus.
                c=min(components,key=lambda c:np.linalg.norm(c['center']-parameters[j,:2]))
                if np.linalg.norm(c['center']-parameters[j,:2])>max(20,c['axes'][1]):rejected+=1;continue
                patch,coords=channels(image[j],r,c)
                y=map_coordinates(mask[j].astype(np.float32),coords,order=1,mode='constant')
                if y.sum()<2:rejected+=1;continue
                patches.append(patch);masks.append(y)
                manifest.append({'background_index':int(i),'background_image':records[i]['image'],'variant':variant,'normal':False,
                                 'synthetic_validation':int(i) in held,'parameters':parameters[j].tolist()})
                if len(examples)<8:examples.append({'patch':patch,'mask':y})
                if variant==0 and i%4==0:
                    patch,_=channels(backgrounds[i,0],{k:v[j] for k,v in clean_residual.items()},c)
                    patches.append(patch);masks.append(np.zeros((SIZE,SIZE),np.float32))
                    manifest.append({'background_index':int(i),'background_image':records[i]['image'],'variant':-1,'normal':True,
                                     'synthetic_validation':int(i) in held})
        if start%80==0:print(json.dumps({'backgrounds':start+len(indices),'crops':len(manifest),'rejected':rejected}),flush=True)
    np.save(CACHE/'patches.npy',np.asarray(patches));np.save(CACHE/'masks.npy',np.asarray(masks))
    np.savez_compressed(OUT/'synthetic_examples.npz',patches=np.asarray([e['patch'] for e in examples]),masks=np.asarray([e['mask'] for e in examples]))
    hw2.write_json(OUT/'synthetic_manifest.json',manifest)
    hw2.write_json(OUT/'synthetic_protocol.json',{'source_sha256':sha(__file__),'attempted':attempted,'rejected':rejected,
        'accepted_positive_crops':sum(not m['normal'] for m in manifest),'normal_crops':sum(m['normal'] for m in manifest),
        'backgrounds':800,'fitting_background_indices':sorted(set(range(800))-held),'validation_background_indices':sorted(held),
        'official_test_loaded':False,'real_defect_masks_loaded':False,'channels_identical_to_real_roi':True,
        'ranges':{'half_length_px':[8,60],'curvature_px':[-12,12],'sigma_px':[.45,2.15],'amplitude':[.12,.67],'bipolar_fraction':.5},
        'disclosure':'Synthetic precise pixel support pretrains an encoder. It is not a DAGM weak ellipse and is never used as a real evaluation target. Backgrounds come exclusively from the 800 original AE training normals. Validation is grouped by background image.'})
    print(json.dumps({'prepared':len(manifest),'positive':sum(not m['normal'] for m in manifest)}),flush=True)


class Segmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=previous.WidthHead(previous.DEFAULT).encoder
        def block(a,b):return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.SiLU())
        self.d2=block(40,16);self.d1=block(24,8);self.head=nn.Conv2d(8,1,1)

    def forward(self,x):
        a=self.encoder[:2](x);b=self.encoder[2:4](a);c=self.encoder[4:6](b)
        z=self.d2(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=True),b],1))
        z=self.d1(torch.cat([F.interpolate(z,size=a.shape[-2:],mode='bilinear',align_corners=True),a],1))
        return F.interpolate(self.head(z),size=x.shape[-2:],mode='bilinear',align_corners=True)[:,0]


def loss(logits,target):
    p=logits.sigmoid();inter=(p*target).sum((1,2));den=p.sum((1,2))+target.sum((1,2))
    positive=target.sum((1,2))>0
    dice=(1-(2*inter[positive]+1)/(den[positive]+1)).mean() if positive.any() else logits.sum()*0
    weight=1+4*target
    return dice+.3*(F.binary_cross_entropy_with_logits(logits,target,reduction='none')*weight).mean()


@torch.inference_mode()
def metrics(model,x,y,indices,device):
    model.eval();tp=fp=fn=0;total=0.;n=0
    for start in range(0,len(indices),32):
        current=indices[start:start+32];a=torch.tensor(x[current],device=device);b=torch.tensor(y[current],device=device)
        z=model(a);prediction=z>0;truth=b>.5
        tp+=int((prediction&truth).sum());fp+=int((prediction&~truth).sum());fn+=int((~prediction&truth).sum())
        total+=float(loss(z,b))*len(current);n+=len(current)
    return {'precise_synthetic_pixel_f1':2*tp/max(2*tp+fp+fn,1),'objective':total/n,'tp':tp,'fp':fp,'fn':fn}


def train():
    hw2.seed_everything(PRETRAIN['seed']);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    manifest=v2.read(OUT/'synthetic_manifest.json');x=np.load(CACHE/'patches.npy',mmap_mode='r');y=np.load(CACHE/'masks.npy',mmap_mode='r')
    fitting=np.array([i for i,m in enumerate(manifest) if not m['synthetic_validation']]);held=np.array([i for i,m in enumerate(manifest) if m['synthetic_validation']])
    assert set(manifest[i]['background_index'] for i in fitting).isdisjoint(manifest[i]['background_index'] for i in held)
    model=Segmenter().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=PRETRAIN['learning_rate'],weight_decay=PRETRAIN['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,PRETRAIN['epochs'],eta_min=5e-5)
    rng=np.random.default_rng(PRETRAIN['seed']);best=-1.;best_epoch=0;stale=0;history=[]
    for epoch in range(1,PRETRAIN['epochs']+1):
        model.train();order=rng.permutation(fitting);total=0.;started=time.time()
        for start in range(0,len(order),PRETRAIN['batch_size']):
            current=order[start:start+PRETRAIN['batch_size']]
            a=torch.tensor(x[current],device=device);b=torch.tensor(y[current],device=device)
            a,b=roi.augment(a,b)
            objective=loss(model(a),b);optimizer.zero_grad(set_to_none=True);objective.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            total+=float(objective.detach())*len(current)
        scheduler.step();val=metrics(model,x,y,held,device)
        row={'epoch':epoch,'fitting_objective':total/len(fitting),'validation':val,'seconds':time.time()-started};history.append(row)
        if val['precise_synthetic_pixel_f1']>best:
            best=val['precise_synthetic_pixel_f1'];best_epoch=epoch;stale=0
            torch.save({'encoder_state':model.encoder.state_dict(),'segmenter_state':model.state_dict(),'epoch':epoch,'config':PRETRAIN},OUT/'pretrained_encoder.pt')
        else:stale+=1
        hw2.write_json(OUT/'pretraining_history.json',history)
        print(json.dumps({'epoch':epoch,'synthetic_validation_f1':val['precise_synthetic_pixel_f1'],'seconds':round(row['seconds'],1)}),flush=True)
        if stale>=PRETRAIN['patience']:break
    state=torch.load(OUT/'pretrained_encoder.pt',map_location=device,weights_only=True);model.load_state_dict(state['segmenter_state'])
    result={'config':PRETRAIN,'best_epoch':best_epoch,'fitting':metrics(model,x,y,fitting,device),'validation':metrics(model,x,y,held,device),
            'fitting_crops':len(fitting),'validation_crops':len(held),'source_sha256':sha(__file__),
            'checkpoint_sha256':sha(OUT/'pretrained_encoder.pt'),'official_test_loaded':False,'real_defect_masks_loaded':False,
            'background_group_isolation_verified':True,'interpretation':'Scores measure precise synthetic support, not real DAGM weak-mask pixel F1.'}
    hw2.write_json(OUT/'pretraining_result.json',result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','train']);args=p.parse_args()
    {'prepare':prepare,'train':train}[args.command]()

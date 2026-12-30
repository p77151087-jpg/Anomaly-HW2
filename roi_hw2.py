"""Round 6: small supervised ellipse head over fixed AE residual crops.

The AE weights stay normal-only. This new head learns from real Train weak masks.
Outer held-out images never select epochs; a fitting-only inner split does so.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from sklearn.model_selection import StratifiedKFold, train_test_split
import torch
from torch import nn
from torch.nn import functional as F
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import bottleneck_hw2 as diag

OUT=hw2.RESULTS/'roi_v6'
CACHE=hw2.ROOT/'.cache/roi_v6'
SIZE=96
EXTENT=3.
DEFAULT=dict(mode='cnn',loss='dice',epochs=300,learning_rate=.001,weight_decay=.003,
             batch_size=32,dropout=.15,augmentation=True)


def crop_channels(image, original, signed, agreement, component):
    """Pure input transform: center/scale/orientation come from detector only."""
    center,vectors=np.asarray(component['center']),np.asarray(component['vectors'])
    scale=max(float(component['axes'][1]),1.)
    t=np.linspace(-EXTENT,EXTENT,SIZE,dtype=np.float32)
    vv,uu=np.meshgrid(t,t,indexing='ij')
    coords=center[:,None,None]+np.einsum('ab,bhw->ahw',vectors,np.stack([vv,uu]))*scale
    # A local high-pass image suppresses low-frequency background texture.
    channels=[image-gaussian_filter(image,3),original,signed,agreement]
    patch=np.stack([map_coordinates(a,coords,order=1,mode='reflect') for a in channels])
    patch*=np.array([6.,4.,5.,6.],np.float32)[:,None,None]
    return patch.astype(np.float32),coords,scale


def prepare():
    hw2.seed_everything()
    entries=v2.read(multi.OUT/'validation_components.json')
    images=np.load(v2.CACHE/'images.npy',mmap_mode='r')
    originals=np.load(v2.CACHE/'signed.npy',mmap_mode='r')
    a=np.load(v2.CACHE/'denoise_seed42.npy',mmap_mode='r')
    b=np.load(v2.CACHE/'denoise_seed123.npy',mmap_mode='r')
    agreement=np.load(v2.CACHE/'ensemble.npy',mmap_mode='r')
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r')
    patches,masks,features,axes,scales,metadata=[],[],[],[],[],[]
    for i,e in enumerate(entries):
        signed=(a[i]+b[i])/2
        for j,c in enumerate(e['components']):
            if not multi.eligible(c):continue
            patch,coords,scale=crop_channels(images[i],originals[i],signed,agreement[i],c)
            matched=(j==e.get('diagnostic_nearest_component') and
                     np.linalg.norm(np.array(c['center'])-e['label_geometry']['center'])<=10)
            patches.append(patch)
            masks.append(map_coordinates(truth[i].astype(np.float32),coords,order=1,mode='constant',cval=0))
            features.append(multi.inputs(c,'ratio_kernel'))
            axes.append(np.asarray(e['label_geometry']['axes'])/scale if matched else [0.,0.])
            scales.append(scale)
            metadata.append({'image_index':i,'component_index':j,'matched':bool(matched)})
    CACHE.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(CACHE/'patches.npz',patches=np.asarray(patches),masks=np.asarray(masks),
                        features=np.asarray(features,np.float32),axes=np.asarray(axes,np.float32),scales=np.asarray(scales,np.float32))
    hw2.write_json(OUT/'patch_manifest.json',metadata)
    hw2.write_json(OUT/'protocol.json',{'created_at':time.time(),'patch_size':SIZE,'extent_component_lengths':EXTENT,
             'channels':['image high pass','E7 signed residual','mean DAE signed residual','AE agreement'],
             'official_test_loaded':False,'default':DEFAULT,
             'disclosure':'Fixed normal-trained AEs; real Train weak masks supervise the new neural head. Image-grouped folds precede augmentation. Adaptive prior validation reuse remains.'})
    print(json.dumps({'candidate_patches':len(metadata),'positive_patches':sum(m['matched'] for m in metadata)}),flush=True)


class EllipseHead(nn.Module):
    def __init__(self,mode='cnn',dropout=.15):
        super().__init__()
        self.mode=mode
        self.register_buffer('feature_mean',torch.zeros(8))
        self.register_buffer('feature_scale',torch.ones(8))
        if mode=='cnn':
            self.encoder=nn.Sequential(nn.Conv2d(4,8,5,stride=2,padding=2),nn.SiLU(),
                  nn.Conv2d(8,16,3,stride=2,padding=1),nn.SiLU(),
                  nn.Conv2d(16,24,3,stride=2,padding=1),nn.SiLU(),
                  nn.AdaptiveAvgPool2d((4,4)),nn.Flatten())
            dimensions=24*4*4+8
        else:dimensions=8
        self.head=nn.Sequential(nn.Linear(dimensions,32),nn.SiLU(),nn.Dropout(dropout),nn.Linear(32,5))
        nn.init.zeros_(self.head[-1].weight)
        with torch.no_grad():self.head[-1].bias.copy_(torch.tensor([np.log(np.expm1(.45)),np.log(np.expm1(1.9)),0,0,0]))

    def forward(self,patches,features):
        x=(features-self.feature_mean)/self.feature_scale
        if self.mode=='cnn':x=torch.cat([self.encoder(patches),x],1)
        raw=self.head(x)
        return torch.cat([F.softplus(raw[:,:2])+.005,torch.tanh(raw[:,2:4])*.4,torch.tanh(raw[:,4:5])*.7],1)


def ellipse_logits(parameters,size=SIZE):
    axis=torch.linspace(-EXTENT,EXTENT,size,device=parameters.device)
    v,u=torch.meshgrid(axis,axis,indexing='ij')
    v=v[None]-parameters[:,2,None,None];u=u[None]-parameters[:,3,None,None]
    angle=parameters[:,4,None,None]
    cv=torch.cos(angle)*v-torch.sin(angle)*u
    cu=torch.sin(angle)*v+torch.cos(angle)*u
    distance=torch.sqrt((cv/parameters[:,0,None,None].clamp(min=.005))**2+
                        (cu/parameters[:,1,None,None].clamp(min=.005))**2+1e-8)
    return (1-distance)*32


def augment(patches,masks):
    # Same spatial transform for all channels and masks, on fitting batches only.
    n=len(patches);device=patches.device
    angle=(torch.rand(n,device=device)-.5)*.28
    fv=torch.where(torch.rand(n,device=device)>.5,1.,-1.)
    fu=torch.where(torch.rand(n,device=device)>.5,1.,-1.)
    theta=torch.zeros((n,2,3),device=device)
    theta[:,0,0]=torch.cos(angle)*fu;theta[:,0,1]=-torch.sin(angle)*fv
    theta[:,1,0]=torch.sin(angle)*fu;theta[:,1,1]=torch.cos(angle)*fv
    theta[:,:,2]=(torch.rand((n,2),device=device)-.5)*.025
    grid=F.affine_grid(theta,patches.shape,align_corners=True)
    patches=F.grid_sample(patches,grid,align_corners=True,padding_mode='reflection')
    masks=F.grid_sample(masks[:,None],grid,align_corners=True,padding_mode='zeros')[:,0]
    contrast=.85+.3*torch.rand((n,4,1,1),device=device)
    patches=patches*contrast+torch.randn_like(patches)*.006
    return patches,masks


def load():
    hw2.seed_everything()
    entries=v2.read(multi.OUT/'validation_components.json')
    manifest=v2.read(OUT/'patch_manifest.json')
    data=dict(np.load(CACHE/'patches.npz'))
    return entries,manifest,data,np.load(v2.CACHE/'truth.npy',mmap_mode='r')


def patch_indices(manifest,images):
    images=set(int(i) for i in images)
    return np.array([i for i,m in enumerate(manifest) if m['image_index'] in images and m['matched']],dtype=np.int64)


def loss(parameters,mask,target_axes,scales,mode):
    auxiliary=F.smooth_l1_loss(parameters[:,:2],target_axes)
    logits=ellipse_logits(parameters)
    probability=logits.sigmoid()
    physical_weight=(2*EXTENT*scales/(SIZE-1))**2
    intersection=(probability*mask).sum((1,2))
    denominator=probability.sum((1,2))+mask.sum((1,2))
    macro=1-(2*intersection+1)/(denominator+1)
    micro=1-(2*(intersection*physical_weight).sum()+1)/((denominator*physical_weight).sum()+1)
    dice=.3*macro.mean()+.7*micro
    if mode=='parameter':return auxiliary+.1*dice
    return dice+.15*auxiliary+.03*F.binary_cross_entropy_with_logits(logits,mask)


@torch.inference_mode()
def predict_parameters(model,data,indices,device):
    model.eval();result=[]
    for start in range(0,len(indices),64):
        ix=indices[start:start+64]
        x=torch.tensor(data['patches'][ix],device=device)
        features=torch.tensor(data['features'][ix],device=device)
        result.append(model(x,features).cpu().numpy())
    return np.concatenate(result) if result else np.empty((0,5))


def prediction(entry,parameters,component_indices):
    shapes=[]
    for value,j in zip(parameters,component_indices):
        c=entry['components'][j]
        scale=max(float(c['axes'][1]),1.)
        vectors=np.asarray(c['vectors'])
        a=float(value[4]);rotation=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
        shapes.append({**c,'axes':np.clip(value[:2]*scale,[1.,4.],[80.,120.]),
                       'center':np.asarray(c['center'])+value[2:4]*scale@vectors.T,'vectors':vectors@rotation})
    return v2.ellipse_prediction(shapes,12,0,0,1.5)


def evaluate(model,data,manifest,entries,truth,images,classifier,device):
    image_set=set(int(i) for i in images)
    indices=[p for p,m in enumerate(manifest) if m['image_index'] in image_set and
             classifier.predict_proba([multi.inputs(entries[m['image_index']]['components'][m['component_index']],'shape')])[0,1]>=.5]
    values=predict_parameters(model,data,np.asarray(indices,dtype=int),device)
    mapping={i:[] for i in image_set}
    for value,p in zip(values,indices):mapping[manifest[p]['image_index']].append((value,manifest[p]['component_index']))
    counts=[]
    for i in images:
        current=mapping[int(i)]
        p=prediction({'components':entries[i]['components']},[c[0] for c in current],[c[1] for c in current])
        counts.append(v2.direct_metrics(p,truth[i]))
    counts=np.asarray(counts)
    return counts,hw2.confusion_metrics(*counts.sum(0))


def train_head(data,manifest,train_images,config,seed,validation=None,context=None):
    hw2.seed_everything(seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train=patch_indices(manifest,train_images)
    model=EllipseHead(config['mode'],config['dropout']).to(device)
    with torch.no_grad():
        model.feature_mean.copy_(torch.tensor(data['features'][train].mean(0),device=device))
        model.feature_scale.copy_(torch.tensor(np.maximum(data['features'][train].std(0),.0001),device=device))
    arrays={k:torch.tensor(data[k][train],device=device) for k in ('patches','features','masks','axes','scales')}
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,config.get('schedule_epochs',config['epochs']),eta_min=5e-5)
    history=[];best=-1.;best_epoch=config['epochs'];best_state=None
    started=time.time()
    for epoch in range(1,config['epochs']+1):
        model.train();total=0.
        order=torch.randperm(len(train),device=device)
        for start in range(0,len(train),config['batch_size']):
            ix=order[start:start+config['batch_size']]
            x,y=arrays['patches'][ix],arrays['masks'][ix]
            if config['augmentation']:x,y=augment(x,y)
            output=model(x,arrays['features'][ix])
            objective=loss(output,y,arrays['axes'][ix],arrays['scales'][ix],config['loss'])
            optimizer.zero_grad(set_to_none=True);objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            total+=float(objective.detach())*len(ix)
        scheduler.step()
        row={'epoch':epoch,'training_objective':total/len(train)}
        if validation is not None and (epoch%10==0 or epoch==config['epochs']):
            entries,truth,classifier=context
            _,measured=evaluate(model,data,manifest,entries,truth,validation,classifier,device)
            row['inner_f1']=measured['f1']
            if measured['f1']>best:
                best=measured['f1'];best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
        history.append(row)
        if epoch%50==0 or epoch==config['epochs']:
            print(json.dumps({'epoch':epoch,'loss':row['training_objective'],'inner_best':best if validation is not None else None,
                              'seconds':round(time.time()-started,1)}),flush=True)
    if best_state is not None:model.load_state_dict(best_state)
    return model,history,best_epoch


def validate(config,seed,output,only_fold=None):
    entries,manifest,data,truth=load()
    labels=np.array([e['defective'] for e in entries])
    directory=OUT/output;directory.mkdir(parents=True,exist_ok=True)
    report_path=directory/'validation.json'
    report=v2.read(report_path) if report_path.exists() else {'config':config,'fold_seed':seed,'folds':[],
                   'protocol':'Fixed AEs. Real Train weak masks supervise ROI head. Inner fitting-only holdout selects epoch; reinitialize and refit outer fitting set. Reused development data, not fresh independent holdout.',
                   'official_test_loaded':False,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    assert report['config']==config and report['fold_seed']==seed
    assert report['source_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for fold,(train,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(entries,labels)):
        if only_fold is not None and fold!=only_fold:continue
        if any(f['fold']==fold for f in report['folds']):continue
        inner_train,inner_val=train_test_split(train,test_size=.25,random_state=6200+fold,stratify=labels[train])
        inner_classifier=multi.fit(entries,inner_train,diag.BASE)[1]
        model,history,epochs=train_head(data,manifest,inner_train,config,7100+fold,inner_val,(entries,truth,inner_classifier))
        del model
        torch.cuda.empty_cache()
        # Preserve the selected scheduler horizon while stopping at the chosen epoch.
        final_config={**config,'epochs':epochs,'schedule_epochs':config['epochs']}
        model,fit_history,_=train_head(data,manifest,train,final_config,7100+fold)
        classifier=multi.fit(entries,train,diag.BASE)[1]
        device=next(model.parameters()).device
        hc,held=evaluate(model,data,manifest,entries,truth,val,classifier,device)
        _,fitting=evaluate(model,data,manifest,entries,truth,train,classifier,device)
        torch.save({'state_dict':model.cpu().state_dict(),'config':config,'epochs':epochs,'seed':7100+fold},directory/f'fold_{fold}.pt')
        row={'fold':fold,'fitting_indices':train.tolist(),'held_out_indices':val.tolist(),
             'inner_fitting_indices':inner_train.tolist(),'inner_validation_indices':inner_val.tolist(),
             'selected_epochs':epochs,'inner_history':history,'fitting_history':fit_history,
             'held_out':held,'fitting':fitting,'held_out_counts':hc.tolist()}
        report['folds'].append(row)
        pooled=np.sum([np.sum(f['held_out_counts'],axis=0) for f in report['folds']],axis=0)
        report['out_of_fold']=hw2.confusion_metrics(*pooled)
        hw2.write_json(report_path,report)
        print(json.dumps({'fold':fold,'epochs':epochs,'fitting_f1':fitting['f1'],'held_f1':held['f1'],'pooled':report['out_of_fold']['f1']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','validate'])
    parser.add_argument('--mode',choices=['cnn','mlp'],default='cnn')
    parser.add_argument('--loss',choices=['dice','parameter'],default='dice')
    parser.add_argument('--epochs',type=int,default=300)
    parser.add_argument('--fold',type=int)
    parser.add_argument('--seed',type=int,default=20261006)
    parser.add_argument('--output',default='cnn_dice')
    args=parser.parse_args()
    if Path(args.output).name!=args.output:parser.error('output must be a directory name')
    config={**DEFAULT,'mode':args.mode,'loss':args.loss,'epochs':args.epochs}
    if args.command=='prepare':prepare()
    else:validate(config,args.seed,args.output,args.fold)

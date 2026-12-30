"""Conservative Dice fine-tuning of existing geometry with inner-only stopping."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from sklearn.model_selection import StratifiedKFold,train_test_split
import torch
from torch import nn
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import geometry_hw2 as geom
import bottleneck_hw2 as diag
import roi_hw2 as roi
import round4_hw2 as v4

OUT=hw2.RESULTS/'overlap_v6'
SETTINGS=dict(epochs=300,learning_rate=.0005,rkhs_penalty=.05,amplitude=.35,mask_size=192)


class OverlapEstimator:
    def __init__(self,base,correction,amplitude=.35):
        self.base=base;self.correction=np.asarray(correction);self.amplitude=amplitude
        if hasattr(base,'steps'):
            self.mean=base.steps[0][1].mean_;self.scale=base.steps[0][1].scale_
            self.basis=base.steps[1][1].X_fit_;self.gamma=base.steps[1][1].gamma
        else:
            spec=base.spec
            self.mean=np.asarray(spec['mean']);self.scale=np.asarray(spec['scale'])
            self.basis=np.asarray(spec['kernel_x']);self.gamma=spec['gamma']

    def kernel(self,x):
        z=(np.asarray(x)-self.mean)/self.scale
        d=np.maximum((z*z).sum(1)[:,None]+(self.basis*self.basis).sum(1)[None]-2*z@self.basis.T,0)
        return np.exp(-self.gamma*d)

    def predict(self,x):
        x=np.asarray(x)
        base=np.clip(self.base.predict(x),x[:,-1,None]*np.array([2.,4.]),x[:,-1,None]*np.array([50.,120.]))
        return base+self.amplitude*np.tanh(self.kernel(x)@self.correction)


def targets(entries,indices,truth):
    masks=[];scales=[];features=[];poses=[];used=[]
    t=np.linspace(-roi.EXTENT,roi.EXTENT,SETTINGS['mask_size'])
    vv,uu=np.meshgrid(t,t,indexing='ij')
    for i in indices:
        e=entries[i];j=e.get('diagnostic_nearest_component')
        if j is None:continue
        c=e['components'][j]
        if np.linalg.norm(np.asarray(c['center'])-e['label_geometry']['center'])>10:continue
        scale=max(c['axes'][1],1.)
        coords=np.asarray(c['center'])[:,None,None]+np.einsum('ab,bhw->ahw',c['vectors'],np.stack([vv,uu]))*scale
        masks.append(map_coordinates(truth[i].astype(np.float32),coords,order=1,mode='constant',cval=0))
        features.append(multi.inputs(c,'ratio_kernel'));poses.append(geom.features(c,'pose'));scales.append(scale);used.append(int(i))
    return np.asarray(masks),np.asarray(features),np.asarray(poses),np.asarray(scales),used


def optimize(entries,truth,training,config,validation=None):
    hw2.seed_everything()
    base,classifier,pose=multi.fit(entries,training,diag.BASE)
    masks,x,pose_x,scales,used=targets(entries,training,truth)
    correction=np.zeros((len(base.steps[1][1].X_fit_),2))
    model=OverlapEstimator(base,correction,config['amplitude'])
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    kernel=torch.tensor(model.kernel(x),device=device,dtype=torch.float32)
    gram=kernel
    baseline=torch.tensor(model.predict(x),device=device,dtype=torch.float32)
    old_pose=pose.predict(pose_x)
    old_pose=np.column_stack([np.clip(old_pose[:,2:4],-10,10)/scales[:,None],np.clip(old_pose[:,4],-.4,.4)])
    poses=torch.tensor(old_pose,device=device,dtype=torch.float32)
    y=torch.tensor(masks,device=device)
    scales_t=torch.tensor(scales,device=device,dtype=torch.float32)
    weights=(2*roi.EXTENT*scales_t/(config['mask_size']-1))**2
    coef=nn.Parameter(torch.zeros_like(kernel[:,:2]))
    optimizer=torch.optim.Adam([coef],lr=config['learning_rate'])
    lower=torch.tensor([2.,4.],device=device)[None]/scales_t[:,None]
    upper=torch.tensor([50.,120.],device=device)[None]/scales_t[:,None]
    best=-1.;best_epoch=0;best_coef=coef.detach().cpu().numpy().copy();history=[]
    if validation is not None:
        counts=multi.metrics(entries,truth,validation,(model,classifier,pose),diag.BASE)
        best=hw2.confusion_metrics(*counts)['f1']
        history.append({'epoch':0,'inner_f1':best})
    for epoch in range(1,config['epochs']+1):
        axes=baseline+config['amplitude']*torch.tanh(kernel@coef)
        axes=torch.minimum(torch.maximum(axes,lower),upper)
        parameters=torch.cat([axes,poses],1)
        probability=roi.ellipse_logits(parameters,config['mask_size']).sigmoid()
        intersection=(probability*y).sum((1,2))
        denominator=probability.sum((1,2))+y.sum((1,2))
        macro=1-(2*intersection+1)/(denominator+1)
        micro=1-(2*(intersection*weights).sum()+1)/((denominator*weights).sum()+1)
        regularity=(coef*(gram@coef)).sum()/len(coef)
        objective=.3*macro.mean()+.7*micro+config['rkhs_penalty']*regularity
        optimizer.zero_grad(set_to_none=True);objective.backward();optimizer.step()
        if epoch%10==0 or epoch==config['epochs']:
            model.correction=coef.detach().cpu().numpy().copy()
            row={'epoch':epoch,'objective':float(objective.detach()),'rkhs_norm_per_example':float(regularity.detach())}
            if validation is not None:
                count=multi.metrics(entries,truth,validation,(model,classifier,pose),diag.BASE)
                row['inner_f1']=hw2.confusion_metrics(*count)['f1']
                if row['inner_f1']>best:
                    best=row['inner_f1'];best_epoch=epoch;best_coef=model.correction.copy()
            history.append(row)
    if validation is not None:model.correction=best_coef
    else:model.correction=coef.detach().cpu().numpy().copy()
    return (model,classifier,pose),history,best_epoch


def export(models):
    model,classifier,pose=models
    return {'base':v4.export(model.base),'correction':model.correction.tolist(),'amplitude':model.amplitude,
            'classifier':v4.export(classifier,'classifier'),'pose':v4.export(pose)}


def restore(spec):
    return (OverlapEstimator(v4.FrozenEstimator(spec['base']),spec['correction'],spec['amplitude']),
            v4.FrozenEstimator(spec['classifier']),v4.FrozenEstimator(spec['pose']))


def validate(seed,output,config):
    entries,truth=diag.load()
    labels=np.array([e['defective'] for e in entries])
    directory=OUT/output;directory.mkdir(parents=True,exist_ok=True)
    result={'config':config,'fold_seed':seed,'folds':[],'official_test_loaded':False,
            'protocol':'Initial KRR and classifier use fitting labels. Inner fitting-only 25% holdout selects 0..300 Dice updates; refit all outer fitting data. Zero updates is retained as an option. Prior adaptive validation reuse remains.',
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for fold,(train,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(entries,labels)):
        inner_train,inner_val=train_test_split(train,test_size=.25,random_state=6200+fold,stratify=labels[train])
        _,history,epochs=optimize(entries,truth,inner_train,config,inner_val)
        models,fit_history,_=optimize(entries,truth,train,{**config,'epochs':epochs})
        hc=np.asarray([v2.direct_metrics(multi.predict({'components':entries[i]['components']},models,diag.BASE),truth[i]) for i in val])
        fitted=multi.metrics(entries,truth,train,models,diag.BASE)
        row={'fold':fold,'selected_epochs':epochs,'fitting_indices':train.tolist(),'held_out_indices':val.tolist(),
             'inner_fitting_indices':inner_train.tolist(),'inner_validation_indices':inner_val.tolist(),
             'inner_history':history,'fitting_history':fit_history,'held_out':hw2.confusion_metrics(*hc.sum(0)),
             'fitting':hw2.confusion_metrics(*fitted),'held_out_counts':hc.tolist()}
        result['folds'].append(row)
        pooled=np.sum([np.sum(f['held_out_counts'],0) for f in result['folds']],0)
        result['out_of_fold']=hw2.confusion_metrics(*pooled)
        hw2.write_json(directory/f'fold_{fold}.json',export(models))
        hw2.write_json(directory/'validation.json',result)
        print(json.dumps({'fold':fold,'epochs':epochs,'fit':row['fitting']['f1'],'held':row['held_out']['f1'],'pooled':result['out_of_fold']['f1']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=20261006)
    p.add_argument('--output',default='dice')
    p.add_argument('--penalty',type=float,default=.05)
    args=p.parse_args()
    if Path(args.output).name!=args.output:p.error('output must be directory name')
    validate(args.seed,args.output,{**SETTINGS,'rkhs_penalty':args.penalty})

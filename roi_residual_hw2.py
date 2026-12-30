"""Cross-fitted teacher plus a bounded CNN correction learned with Dice loss.

Teacher predictions for fitting images are themselves out of fold, so the CNN
does not learn corrections to artificially optimistic in-sample teacher outputs.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold,train_test_split
import torch
from torch import nn
from torch.nn import functional as F
import hw2
import optimize_hw2 as v2
import geometry_hw2 as geom
import multiscale_hw2 as multi
import bottleneck_hw2 as diag
import roi_hw2 as roi
import round4_hw2 as v4

OUT=hw2.RESULTS/'roi_residual_v6'
CONFIG=dict(epochs=400,learning_rate=.0005,weight_decay=.003,batch_size=32,dropout=.1,
            correction_limits=[.35,.15,.06,.06,.18],penalty=.1)


def teacher_parameters(entries,manifest,models):
    values=[]
    for m in manifest:
        c=entries[m['image_index']]['components'][m['component_index']]
        scale=max(c['axes'][1],1.)
        axes=models[0].predict([multi.inputs(c,'ratio_kernel')])[0]*scale
        pose=models[2].predict([geom.features(c,'pose')])[0]
        values.append([*np.clip(axes,[2,4],[50,120])/scale,*np.clip(pose[2:4],-10,10)/scale,np.clip(pose[4],-.4,.4)])
    return np.asarray(values,np.float32)


def cross_fitted_teacher(entries,manifest,training):
    labels=np.array([entries[i]['defective'] for i in training])
    result=np.zeros((len(manifest),5),np.float32)
    assignments=[]
    for a,b in StratifiedKFold(3,shuffle=True,random_state=6800).split(training,labels):
        fitting,held=np.asarray(training)[a],np.asarray(training)[b]
        models=multi.fit(entries,fitting,diag.BASE)
        current=teacher_parameters(entries,manifest,models)
        indices=[i for i,m in enumerate(manifest) if m['image_index'] in set(held)]
        result[indices]=current[indices]
        assignments.append({'fitting_indices':fitting.tolist(),'held_out_indices':held.tolist()})
    return result,assignments


class ResidualHead(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.config=config
        self.register_buffer('mean',torch.zeros(8));self.register_buffer('std',torch.ones(8))
        self.register_buffer('limits',torch.tensor(config['correction_limits']))
        self.encoder=nn.Sequential(nn.Conv2d(4,8,5,2,2),nn.SiLU(),nn.Conv2d(8,16,3,2,1),nn.SiLU(),
                                   nn.Conv2d(16,24,3,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(24*16+8+5,32),nn.SiLU(),nn.Dropout(config['dropout']),nn.Linear(32,5))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def forward(self,patches,features,base):
        x=torch.cat([self.encoder(patches),(features-self.mean)/self.std,base],1)
        delta=torch.tanh(self.head(x))*self.limits
        value=base+delta
        value=torch.cat([value[:,:2].clamp(min=.005),value[:,2:]],1)
        return value,delta


def augment(patches,masks,base):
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
    masks=F.grid_sample(masks[:,None],grid,align_corners=True)[:,0]
    matrix=theta[:,:2,:2][:,[1,0]][:,:,[1,0]]
    shift=theta[:,[1,0],2]*roi.EXTENT
    center=torch.bmm(matrix.transpose(1,2),(base[:,2:4]-shift).unsqueeze(-1)).squeeze(-1)
    major=torch.stack([torch.sin(base[:,4]),torch.cos(base[:,4])],1)
    direction=torch.bmm(matrix.transpose(1,2),major.unsqueeze(-1)).squeeze(-1)
    direction*=torch.where(direction[:,1:2]<0,-1.,1.)
    output_base=torch.cat([base[:,:2],center,torch.atan2(direction[:,0:1],direction[:,1:2])],1)
    patches=patches*(.9+.2*torch.rand((n,4,1,1),device=device))+torch.randn_like(patches)*.003
    return patches,masks,output_base


@torch.inference_mode()
def evaluate(model,data,manifest,entries,truth,images,models,device):
    if model is None:
        counts=np.asarray([v2.direct_metrics(multi.predict({'components':entries[i]['components']},models,diag.BASE),truth[i]) for i in images])
        return counts,hw2.confusion_metrics(*counts.sum(0))
    model.eval()
    base=teacher_parameters(entries,manifest,models)
    selected=set(int(i) for i in images)
    indices=np.asarray([p for p,m in enumerate(manifest) if m['image_index'] in selected and
                       models[1].predict_proba([multi.inputs(entries[m['image_index']]['components'][m['component_index']],'shape')])[0,1]>=.5],int)
    values=[]
    for start in range(0,len(indices),64):
        ix=indices[start:start+64]
        value,_=model(torch.tensor(data['patches'][ix],device=device),torch.tensor(data['features'][ix],device=device),torch.tensor(base[ix],device=device))
        values.extend(value.cpu().numpy())
    mapping={i:[] for i in selected}
    for value,p in zip(values,indices):mapping[manifest[p]['image_index']].append((value,manifest[p]['component_index']))
    counts=[]
    for i in images:
        current=mapping[int(i)]
        predicted=roi.prediction({'components':entries[i]['components']},[x[0] for x in current],[x[1] for x in current])
        counts.append(v2.direct_metrics(predicted,truth[i]))
    counts=np.asarray(counts)
    return counts,hw2.confusion_metrics(*counts.sum(0))


def train(data,manifest,entries,truth,images,config,seed,validation=None):
    hw2.seed_everything(seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base,assignments=cross_fitted_teacher(entries,manifest,images)
    ix=roi.patch_indices(manifest,images)
    model=ResidualHead(config).to(device)
    with torch.no_grad():
        model.mean.copy_(torch.tensor(data['features'][ix].mean(0),device=device))
        model.std.copy_(torch.tensor(np.maximum(data['features'][ix].std(0),.0001),device=device))
    arrays={k:torch.tensor(data[k][ix],device=device) for k in ('patches','features','masks','axes','scales')}
    base=torch.tensor(base[ix],device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,config.get('schedule_epochs',config['epochs']),eta_min=5e-5)
    models=multi.fit(entries,images,diag.BASE)
    best=-1.;best_epoch=0;best_state=None;history=[]
    if validation is not None:
        _,metric=evaluate(None,data,manifest,entries,truth,validation,models,device)
        best=metric['f1'];history.append({'epoch':0,'inner_f1':best})
    for epoch in range(1,config['epochs']+1):
        model.train();order=torch.randperm(len(ix),device=device);total=0.
        for start in range(0,len(ix),config['batch_size']):
            index=order[start:start+config['batch_size']]
            x,y,p=augment(arrays['patches'][index],arrays['masks'][index],base[index])
            values,delta=model(x,arrays['features'][index],p)
            objective=roi.loss(values,y,arrays['axes'][index],arrays['scales'][index],'dice')+config['penalty']*(delta/model.limits).square().mean()
            optimizer.zero_grad(set_to_none=True);objective.backward();nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
            total+=float(objective.detach())*len(index)
        scheduler.step()
        if epoch%10==0 or epoch==config['epochs']:
            row={'epoch':epoch,'training_objective':total/len(ix)}
            if validation is not None:
                _,metric=evaluate(model,data,manifest,entries,truth,validation,models,device)
                row['inner_f1']=metric['f1']
                if metric['f1']>best:
                    best=metric['f1'];best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
            history.append(row)
        if epoch%100==0:print(json.dumps({'epoch':epoch,'inner_best':best if validation is not None else None}),flush=True)
    if validation is not None:
        if best_state is not None:model.load_state_dict(best_state)
        else:model=None
    elif config['epochs']==0:model=None
    return model,models,history,best_epoch,assignments


def validate(seed,output,config):
    entries,manifest,data,truth=roi.load()
    labels=np.array([e['defective'] for e in entries])
    directory=OUT/output;directory.mkdir(parents=True,exist_ok=True)
    result={'config':config,'fold_seed':seed,'folds':[],'official_test_loaded':False,
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'protocol':'Outer five folds; fitting-only 25% inner holdout selects epochs including zero. Teacher inputs for CNN fitting images are cross-fitted within that fitting group. Augmentation only after grouping. Conditional on adaptively reused Train validation.'}
    for fold,(fitting,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(entries,labels)):
        a,b=train_test_split(fitting,test_size=.25,random_state=6200+fold,stratify=labels[fitting])
        _,_,history,epochs,inner_assignments=train(data,manifest,entries,truth,a,config,8100+fold,b)
        model,models,fit_history,_,assignments=train(data,manifest,entries,truth,fitting,{**config,'epochs':epochs,'schedule_epochs':config['epochs']},8100+fold)
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        hc,hmetric=evaluate(model,data,manifest,entries,truth,held,models,device)
        _,tmetric=evaluate(model,data,manifest,entries,truth,fitting,models,device)
        row={'fold':fold,'selected_epochs':epochs,'fitting_indices':fitting.tolist(),'held_out_indices':held.tolist(),
             'inner_fitting_indices':a.tolist(),'inner_validation_indices':b.tolist(),'teacher_cross_fitting':assignments,
             'inner_teacher_cross_fitting':inner_assignments,'inner_history':history,'fitting_history':fit_history,
             'held_out_counts':hc.tolist(),'held_out':hmetric,'fitting':tmetric}
        result['folds'].append(row)
        result['out_of_fold']=hw2.confusion_metrics(*np.sum([np.sum(f['held_out_counts'],0) for f in result['folds']],0))
        torch.save({'state_dict':model.cpu().state_dict() if model is not None else None,'config':config,
                    'teacher':[v4.export(m,'classifier' if j==1 else 'regression') for j,m in enumerate(models)]},directory/f'fold_{fold}.pt')
        hw2.write_json(directory/'validation.json',result)
        print(json.dumps({'fold':fold,'epochs':epochs,'fit':tmetric['f1'],'held':hmetric['f1'],'pooled':result['out_of_fold']['f1']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=20261006);p.add_argument('--output',default='bounded_cnn')
    args=p.parse_args()
    if Path(args.output).name!=args.output:p.error('output must be directory name')
    validate(args.seed,args.output,CONFIG)

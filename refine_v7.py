"""Controlled resolution/width/angle experiments with image-grouped stopping."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates,gaussian_filter
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import bottleneck_hw2 as diag
import roi_hw2 as roi
import roi_residual_hw2 as old
import round4_hw2 as v4

OUT=hw2.RESULTS/'optimization_v7'
CACHE=hw2.ROOT/'.cache/refine_v7'
DEFAULT=dict(size=192,mode='width',epochs=250,patience=80,learning_rate=.001,
             dropout=.15,weight_decay=.003,penalty=.05,batch_size=32)


def source_hash():return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def prepare():
    hw2.seed_everything();CACHE.mkdir(parents=True,exist_ok=True)
    entries=v2.read(multi.OUT/'validation_components.json')
    manifest=v2.read(roi.OUT/'patch_manifest.json')
    arrays={k:np.load(v2.CACHE/f'{k}.npy',mmap_mode='r') for k in ('images','signed','denoise_seed42','denoise_seed123','ensemble','truth')}
    t=np.linspace(-roi.EXTENT,roi.EXTENT,256,dtype=np.float32)
    v,u=np.meshgrid(t,t,indexing='ij');patches=[];masks=[]
    for m in manifest:
        i,j=m['image_index'],m['component_index'];c=entries[i]['components'][j]
        scale=max(c['axes'][1],1.)
        coords=np.asarray(c['center'])[:,None,None]+np.einsum('ab,bhw->ahw',c['vectors'],np.stack([v,u]))*scale
        image=arrays['images'][i]
        channels=[image-gaussian_filter(image,3),arrays['signed'][i],
                  (arrays['denoise_seed42'][i]+arrays['denoise_seed123'][i])/2,arrays['ensemble'][i]]
        x=np.stack([map_coordinates(a,coords,order=1,mode='reflect') for a in channels])
        patches.append((x*np.array([6.,4.,5.,6.],np.float32)[:,None,None]).astype(np.float32))
        masks.append(map_coordinates(arrays['truth'][i].astype(np.float32),coords,order=1,mode='constant'))
    np.save(CACHE/'patches256.npy',np.asarray(patches));np.save(CACHE/'masks256.npy',np.asarray(masks))
    hw2.write_json(OUT/'input_protocol.json',{'size':256,'candidate_patches':len(manifest),'positive_patches':sum(m['matched'] for m in manifest),
        'official_test_loaded':False,'label_free_crop_geometry':True,'source_sha256':source_hash(),
        'description':'Same image groups, channels, extent and detector geometry as round 6; higher input sampling resolution.'})
    print('Prepared 256px input crops',len(manifest),flush=True)


def load(size):
    entries,manifest,data,truth=roi.load()
    if size!=96:
        x=torch.from_numpy(np.load(CACHE/'patches256.npy'))
        y=torch.from_numpy(np.load(CACHE/'masks256.npy'))[:,None]
        if size!=256:
            x=F.interpolate(x,size=(size,size),mode='bilinear',align_corners=True)
            y=F.interpolate(y,size=(size,size),mode='bilinear',align_corners=True)
        data['patches']=x.numpy();data['masks']=y[:,0].numpy()
    return entries,manifest,data,truth


class WidthHead(nn.Module):
    def __init__(self,config):
        super().__init__();self.mode=config['mode']
        self.register_buffer('mean',torch.zeros(8));self.register_buffer('std',torch.ones(8))
        self.encoder=nn.Sequential(nn.Conv2d(4,8,5,2,2),nn.SiLU(),nn.Conv2d(8,16,3,2,1),nn.SiLU(),
                                   nn.Conv2d(16,24,3,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(24*16+8+5,32),nn.SiLU(),nn.Dropout(config['dropout']),nn.Linear(32,2))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def forward(self,x,features,base):
        value=self.head(torch.cat([self.encoder(x),(features-self.mean)/self.std,base],1))
        correction=torch.tanh(value)
        width=base[:,0:1]*torch.exp(correction[:,0:1]*np.log(2))
        angle=base[:,4:5]+(.2*correction[:,1:2] if self.mode=='width_angle' else 0)
        return torch.cat([width,base[:,1:4],angle],1),correction[:,:2 if self.mode=='width_angle' else 1]


def objective(value,mask,axes,scales,delta,config):
    # Match full-image inference bounds while differentiating inside the bounds.
    lower=torch.tensor([2.,4.],device=value.device)/scales[:,None]
    upper=torch.tensor([50.,120.],device=value.device)/scales[:,None]
    value=torch.cat([torch.minimum(torch.maximum(value[:,:2],lower),upper),value[:,2:]],1)
    probability=roi.ellipse_logits(value,config['size']).sigmoid()
    inter=(probability*mask).sum((1,2));denom=probability.sum((1,2))+mask.sum((1,2))
    weights=(2*roi.EXTENT*scales/(config['size']-1))**2
    dice=.3*(1-(2*inter+1)/(denom+1)).mean()+.7*(1-(2*(inter*weights).sum()+1)/((denom*weights).sum()+1))
    axes_target=axes[:,0].clamp(min=.005)
    width=F.smooth_l1_loss(value[:,0].clamp(min=.005).log(),axes_target.log())
    return dice+.2*width+config['penalty']*delta.square().mean()


def prediction(entry,values,js):
    shapes=[]
    for value,j in zip(values,js):
        c=entry['components'][j];scale=max(c['axes'][1],1.);vectors=np.asarray(c['vectors']);a=value[4]
        shapes.append({**c,'axes':np.clip(value[:2]*scale,[2,4],[50,120]),
                       'center':np.asarray(c['center'])+value[2:4]*scale@vectors.T,
                       'vectors':vectors@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])})
    return v2.ellipse_prediction(shapes,12,0,0,1.5)


@torch.inference_mode()
def evaluate(model,data,manifest,entries,truth,indices,models,device):
    if model is None:
        counts=np.asarray([v2.direct_metrics(multi.predict({'components':entries[i]['components']},models,diag.BASE),truth[i]) for i in indices])
        return counts,hw2.confusion_metrics(*counts.sum(0))
    model.eval();base=old.teacher_parameters(entries,manifest,models);selected=set(indices)
    ix=[p for p,m in enumerate(manifest) if m['image_index'] in selected and
        models[1].predict_proba([multi.inputs(entries[m['image_index']]['components'][m['component_index']],'shape')])[0,1]>=.5]
    mapping={i:[] for i in selected};values=[]
    for start in range(0,len(ix),32):
        current=ix[start:start+32]
        p,_=model(torch.tensor(data['patches'][current],device=device),torch.tensor(data['features'][current],device=device),torch.tensor(base[current],device=device))
        values.extend(p.cpu().numpy())
    for p,k in zip(values,ix):mapping[manifest[k]['image_index']].append((p,manifest[k]['component_index']))
    counts=[]
    for i in indices:
        rows=mapping[i]
        counts.append(v2.direct_metrics(prediction({'components':entries[i]['components']},[x[0] for x in rows],[x[1] for x in rows]),truth[i]))
    counts=np.asarray(counts);return counts,hw2.confusion_metrics(*counts.sum(0))


def train(data,manifest,entries,truth,indices,config,seed,validation=None):
    hw2.seed_everything(seed);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base,assignments=old.cross_fitted_teacher(entries,manifest,indices)
    models=multi.fit(entries,indices,diag.BASE)
    if config['epochs']==0:return None,models,[],0,assignments
    ix=roi.patch_indices(manifest,indices);model=WidthHead(config).to(device)
    with torch.no_grad():
        model.mean.copy_(torch.tensor(data['features'][ix].mean(0),device=device))
        model.std.copy_(torch.tensor(np.maximum(data['features'][ix].std(0),.0001),device=device))
    arrays={k:torch.tensor(data[k][ix],device=device) for k in ('patches','masks','features','axes','scales')}
    base=torch.tensor(base[ix],device=device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,config.get('schedule_epochs',config['epochs']),eta_min=5e-5)
    best=-1.;best_epoch=0;best_state=None;history=[];started=time.time()
    if validation is not None:
        _,metric=evaluate(None,data,manifest,entries,truth,validation,models,device)
        best=metric['f1'];history.append({'epoch':0,'inner_f1':best})
    for epoch in range(1,config['epochs']+1):
        model.train();total=0.
        for current in torch.randperm(len(ix),device=device).split(config['batch_size']):
            x,y,p=old.augment(arrays['patches'][current],arrays['masks'][current],base[current])
            value,delta=model(x,arrays['features'][current],p)
            loss=objective(value,y,arrays['axes'][current],arrays['scales'][current],delta,config)
            optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            total+=float(loss.detach())*len(current)
        scheduler.step()
        if epoch%10==0 or epoch==config['epochs']:
            row={'epoch':epoch,'fitting_objective':total/len(ix)}
            if validation is not None:
                _,metric=evaluate(model,data,manifest,entries,truth,validation,models,device)
                row['inner_f1']=metric['f1']
                if metric['f1']>best:
                    best=metric['f1'];best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
            history.append(row)
        if epoch%50==0:print(json.dumps({'epoch':epoch,'best_epoch':best_epoch,'seconds':round(time.time()-started,1)}),flush=True)
        if validation is not None and epoch>=100 and epoch-best_epoch>=config['patience']:break
    if validation is not None:
        if best_state is not None:model.load_state_dict(best_state)
        else:model=None
    return model,models,history,best_epoch,assignments


def validate(config,seed,output):
    entries,manifest,data,truth=load(config['size']);labels=np.array([e['defective'] for e in entries])
    directory=OUT/output;directory.mkdir(parents=True,exist_ok=True)
    report={'config':config,'fold_seed':seed,'source_sha256':source_hash(),'folds':[],'official_test_loaded':False,
            'protocol':'Outer five image folds; fitting-only 25% inner split selects epochs including zero, then refit. Teachers cross-fitted inside fitting groups. Input augmentation only fitting batches. Adaptive reused validation.'}
    for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(entries,labels)):
        a,b=train_test_split(fit,test_size=.25,random_state=6200+fold,stratify=labels[fit])
        model,_,history,epochs,innerassign=train(data,manifest,entries,truth,a,config,9100+fold,b)
        del model;torch.cuda.empty_cache()
        model,models,fithistory,_,assign=train(data,manifest,entries,truth,fit,{**config,'epochs':epochs,'schedule_epochs':config['epochs']},9100+fold)
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        counts,metric=evaluate(model,data,manifest,entries,truth,held,models,device)
        _,fitting=evaluate(model,data,manifest,entries,truth,fit,models,device)
        row={'fold':fold,'fitting_indices':fit.tolist(),'held_out_indices':held.tolist(),
             'inner_fitting_indices':a.tolist(),'inner_validation_indices':b.tolist(),'selected_epochs':epochs,
             'inner_history':history,'fitting_history':fithistory,'teacher_cross_fitting':assign,'inner_teacher_cross_fitting':innerassign,
             'held_out_counts':counts.tolist(),'held_out':metric,'fitting':fitting}
        report['folds'].append(row)
        report['out_of_fold']=hw2.confusion_metrics(*np.sum([np.sum(f['held_out_counts'],0) for f in report['folds']],0))
        torch.save({'state_dict':model.cpu().state_dict() if model is not None else None,'config':config,
                    'teacher':[v4.export(m,'classifier' if i==1 else 'regression') for i,m in enumerate(models)]},directory/f'fold_{fold}.pt')
        hw2.write_json(directory/'validation.json',report)
        print(json.dumps({'fold':fold,'size':config['size'],'mode':config['mode'],'epochs':epochs,'held':metric['f1'],'fit':fitting['f1'],'pooled':report['out_of_fold']['f1']}),flush=True)
        del model;torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','validate'])
    p.add_argument('--size',type=int,choices=[96,192,256],default=192)
    p.add_argument('--mode',choices=['width','width_angle'],default='width')
    p.add_argument('--seed',type=int,default=20261006);p.add_argument('--output',default='width192')
    args=p.parse_args()
    if Path(args.output).name!=args.output:p.error('output must be a directory name')
    with threadpool_limits(limits=4):
        if args.command=='prepare':prepare()
        else:validate({**DEFAULT,'size':args.size,'mode':args.mode},args.seed,args.output)

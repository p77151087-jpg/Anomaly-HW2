"""Matched target-alignment transfer experiment with fold-specific encoders."""
from __future__ import annotations
import argparse
import copy
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import torch
from torch import nn
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import bottleneck_hw2 as diag
import roi_hw2 as roi
import roi_residual_hw2 as old
import round4_hw2 as v4
import refine_v7 as previous
import synthetic_v8 as precise
import transfer_v8 as control
import weak_synthetic_v9 as synthetic

OUT=synthetic.OUT
CONFIG=dict(control.CONFIG)
VARIANTS=['weak_finetune','weak_frozen']


class TransferHead(previous.WidthHead):
    def __init__(self,config,variant,checkpoint):
        super().__init__(config)
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.encoder.load_state_dict(state['encoder_state'])
        if variant.endswith('frozen'):
            for parameter in self.encoder.parameters():parameter.requires_grad_(False)


def train(data,manifest,entries,truth,indices,config,variant,seed,checkpoint,validation=None):
    hw2.seed_everything(seed);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base,assignments=old.cross_fitted_teacher(entries,manifest,indices);models=multi.fit(entries,indices,diag.BASE)
    if config['epochs']==0:return None,models,[],0,assignments
    ix=roi.patch_indices(manifest,indices);model=TransferHead(config,variant,checkpoint).to(device)
    with torch.no_grad():
        model.mean.copy_(torch.tensor(data['features'][ix].mean(0),device=device))
        model.std.copy_(torch.tensor(np.maximum(data['features'][ix].std(0),.0001),device=device))
    arrays={k:torch.tensor(data[k][ix],device=device) for k in ('patches','masks','features','axes','scales')}
    base=torch.tensor(base[ix],device=device)
    groups=[{'params':model.head.parameters(),'lr':config['learning_rate']}]
    if not variant.endswith('frozen'):groups.append({'params':model.encoder.parameters(),'lr':config['encoder_learning_rate']})
    optimizer=torch.optim.AdamW(groups,weight_decay=config['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,config.get('schedule_epochs',config['epochs']),eta_min=5e-5)
    best=-1.;best_epoch=0;best_state=None;history=[]
    if validation is not None:
        _,metric=previous.evaluate(None,data,manifest,entries,truth,validation,models,device)
        best=metric['f1'];history.append({'epoch':0,'inner_f1':best})
    for epoch in range(1,config['epochs']+1):
        model.train();total=0.
        for current in torch.randperm(len(ix),device=device).split(config['batch_size']):
            x,y,p=old.augment(arrays['patches'][current],arrays['masks'][current],base[current])
            value,delta=model(x,arrays['features'][current],p)
            objective=previous.objective(value,y,arrays['axes'][current],arrays['scales'][current],delta,config)
            optimizer.zero_grad(set_to_none=True);objective.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            total+=float(objective.detach())*len(current)
        scheduler.step()
        if epoch%10==0 or epoch==config['epochs']:
            row={'epoch':epoch,'fitting_objective':total/len(ix)}
            if validation is not None:
                _,metric=previous.evaluate(model,data,manifest,entries,truth,validation,models,device)
                row['inner_f1']=metric['f1']
                if metric['f1']>best:
                    best=metric['f1'];best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
            history.append(row)
        if epoch%100==0:print(json.dumps({'variant':variant,'epoch':epoch,'selected_epoch_so_far':best_epoch}),flush=True)
        if validation is not None and epoch>=100 and epoch-best_epoch>=config['patience']:break
    if validation is not None:
        if best_state is not None:model.load_state_dict(best_state)
        else:model=None
    return model,models,history,best_epoch,assignments


def validate(variant,seed,loaded=None):
    entries,manifest,data,truth=previous.load(CONFIG['size']) if loaded is None else loaded
    labels=np.array([e['defective'] for e in entries]);suffix='' if seed==20261006 else '_repeat'
    directory=OUT/(variant+suffix);directory.mkdir(parents=True,exist_ok=True)
    report={'config':CONFIG,'variant':variant,'fold_seed':seed,'folds':[],'official_test_loaded':False,
        'source_sha256':precise.sha(__file__),'synthetic_source_sha256':precise.sha(hw2.ROOT/'weak_synthetic_v9.py'),
        'input_protocol_sha256':precise.sha(OUT/'input_protocol.json'),
        'matched_control':'pretrained_'+variant.split('_',1)[1]+suffix,
        'protocol':'Same real folds, initialization and optimization as round 8. Proxy ellipse rules and encoders fit separately inside each inner/outer fitting set. No Test evaluation. Adaptive validation reuse remains.'}
    for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(entries,labels)):
        a,b=train_test_split(fit,test_size=.25,random_state=6200+fold,stratify=labels[fit])
        pretrain_directory=OUT/f'encoders_{seed}'/f'fold_{fold}'
        inner_checkpoint=synthetic.pretrain(entries,a,pretrain_directory,'inner')
        model,_,history,epochs,innerassign=train(data,manifest,entries,truth,a,CONFIG,variant,9100+fold,inner_checkpoint,b)
        del model;torch.cuda.empty_cache()
        outer_checkpoint=synthetic.pretrain(entries,fit,pretrain_directory,'outer')
        model,models,fithistory,_,assign=train(data,manifest,entries,truth,fit,{**CONFIG,'epochs':epochs,'schedule_epochs':CONFIG['epochs']},variant,9100+fold,outer_checkpoint)
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        counts,metric=previous.evaluate(model,data,manifest,entries,truth,held,models,device)
        _,fitting=previous.evaluate(model,data,manifest,entries,truth,fit,models,device)
        row={'fold':fold,'fitting_indices':fit.tolist(),'held_out_indices':held.tolist(),
            'inner_fitting_indices':a.tolist(),'inner_validation_indices':b.tolist(),'selected_epochs':epochs,
            'inner_history':history,'fitting_history':fithistory,'teacher_cross_fitting':assign,'inner_teacher_cross_fitting':innerassign,
            'inner_pretraining_checkpoint':inner_checkpoint.relative_to(OUT).as_posix(),
            'outer_pretraining_checkpoint':outer_checkpoint.relative_to(OUT).as_posix(),
            'inner_pretraining_sha256':precise.sha(inner_checkpoint),'outer_pretraining_sha256':precise.sha(outer_checkpoint),
            'held_out_counts':counts.tolist(),'held_out':metric,'fitting':fitting}
        report['folds'].append(row)
        report['out_of_fold']=hw2.confusion_metrics(*np.sum([np.sum(f['held_out_counts'],0) for f in report['folds']],0))
        torch.save({'state_dict':model.cpu().state_dict() if model is not None else None,'config':CONFIG,'variant':variant,
            'pretraining_checkpoint':row['outer_pretraining_checkpoint'],
            'teacher':[v4.export(m,'classifier' if i==1 else 'regression') for i,m in enumerate(models)]},directory/f'fold_{fold}.pt')
        hw2.write_json(directory/'validation.json',report)
        print(json.dumps({'variant':variant,'seed':seed,'fold':fold,'epochs':epochs,'held':metric['f1'],
            'fit':fitting['f1'],'pooled':report['out_of_fold']['f1']}),flush=True)
        del model;torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--variant',choices=[*VARIANTS,'all'],default='all')
    p.add_argument('--seed',type=int,choices=[20261006,20261016],default=20261006);args=p.parse_args()
    with threadpool_limits(limits=4):
        loaded=previous.load(CONFIG['size'])
        for variant in VARIANTS if args.variant=='all' else [args.variant]:validate(variant,args.seed,loaded)

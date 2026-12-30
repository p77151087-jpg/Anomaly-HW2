"""Round-nine real transfer trainer with fit-only matched synthetic sampling."""
from __future__ import annotations
import argparse
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import torch
import hw2
import round4_hw2 as v4
import refine_v7 as previous
import synthetic_v8 as precise
import weak_transfer_v9 as control
import aligned_synthetic_v10 as synthetic

OUT=synthetic.OUT
CONFIG=dict(control.CONFIG)
VARIANTS=['aligned_finetune','aligned_frozen']
TransferHead=control.TransferHead


def validate(variant,seed,loaded=None):
    entries,manifest,data,truth=previous.load(CONFIG['size']) if loaded is None else loaded
    labels=np.array([e['defective'] for e in entries]);suffix='' if seed==20261006 else '_repeat'
    directory=OUT/(variant+suffix);directory.mkdir(parents=True,exist_ok=True)
    report={'config':CONFIG,'variant':variant,'fold_seed':seed,'folds':[],'official_test_loaded':False,
        'source_sha256':precise.sha(__file__),'synthetic_source_sha256':precise.sha(hw2.ROOT/'aligned_synthetic_v10.py'),
        'real_trainer_source_sha256':precise.sha(hw2.ROOT/'weak_transfer_v9.py'),
        'input_protocol_sha256':precise.sha(OUT/'input_protocol.json'),
        'matched_control':'weak_'+variant.split('_',1)[1]+suffix,
        'protocol':'Reuse the round-nine real transfer trainer unchanged. Synthetic sampling weights and proxy rules use only each inner/outer fitting set. Same real folds, seeds, initialization, settings and epoch selection. No Test evaluation; adaptive validation reuse remains.'}
    for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(entries,labels)):
        a,b=train_test_split(fit,test_size=.25,random_state=6200+fold,stratify=labels[fit])
        pretrain_directory=OUT/f'encoders_{seed}'/f'fold_{fold}'
        inner_checkpoint=synthetic.pretrain(entries,a,pretrain_directory,'inner')
        model,_,history,epochs,innerassign=control.train(data,manifest,entries,truth,a,CONFIG,variant,9100+fold,inner_checkpoint,b)
        del model;torch.cuda.empty_cache()
        outer_checkpoint=synthetic.pretrain(entries,fit,pretrain_directory,'outer')
        model,models,fithistory,_,assign=control.train(data,manifest,entries,truth,fit,{**CONFIG,'epochs':epochs,'schedule_epochs':CONFIG['epochs']},variant,9100+fold,outer_checkpoint)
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

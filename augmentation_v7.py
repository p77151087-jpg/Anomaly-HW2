"""Single-factor ablation: round-six CNN with augmentation disabled."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import bottleneck_hw2 as diag
import roi_hw2 as roi

OUT=hw2.RESULTS/'optimization_v7/no_augmentation'


def run():
    entries,manifest,data,truth=roi.load();labels=np.array([e['defective'] for e in entries])
    config={**roi.DEFAULT,'augmentation':False}
    OUT.mkdir(parents=True,exist_ok=True)
    report={'config':config,'fold_seed':20261006,'folds':[],'official_test_loaded':False,
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'roi_source_sha256':hashlib.sha256(Path(roi.__file__).read_bytes()).hexdigest(),
            'protocol':'Same round-six CNN, fitting seeds, inner/outer image splits, regularization and epoch budget; only augmentation disabled. Reused development validation.'}
    for fold,(fitting,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=20261006).split(entries,labels)):
        a,b=train_test_split(fitting,test_size=.25,random_state=6200+fold,stratify=labels[fitting])
        inner_classifier=multi.fit(entries,a,diag.BASE)[1]
        model,history,epochs=roi.train_head(data,manifest,a,config,7100+fold,b,(entries,truth,inner_classifier))
        del model;torch.cuda.empty_cache()
        model,fithistory,_=roi.train_head(data,manifest,fitting,{**config,'epochs':epochs,'schedule_epochs':config['epochs']},7100+fold)
        classifier=multi.fit(entries,fitting,diag.BASE)[1];device=next(model.parameters()).device
        counts,heldmetric=roi.evaluate(model,data,manifest,entries,truth,held,classifier,device)
        _,fitmetric=roi.evaluate(model,data,manifest,entries,truth,fitting,classifier,device)
        report['folds'].append({'fold':fold,'selected_epochs':epochs,'fitting_indices':fitting.tolist(),'held_out_indices':held.tolist(),
            'inner_fitting_indices':a.tolist(),'inner_validation_indices':b.tolist(),'inner_history':history,'fitting_history':fithistory,
            'held_out_counts':counts.tolist(),'held_out':heldmetric,'fitting':fitmetric})
        report['out_of_fold']=hw2.confusion_metrics(*np.sum([np.sum(f['held_out_counts'],0) for f in report['folds']],0))
        torch.save({'state_dict':model.cpu().state_dict(),'config':config,'epochs':epochs,'seed':7100+fold},OUT/f'fold_{fold}.pt')
        hw2.write_json(OUT/'validation.json',report)
        print(json.dumps({'fold':fold,'fit':fitmetric['f1'],'held':heldmetric['f1'],'pooled':report['out_of_fold']['f1']}),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):run()

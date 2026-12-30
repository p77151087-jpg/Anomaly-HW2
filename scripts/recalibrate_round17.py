"""Exploratory low-threshold check after inner choices reached the grid floor.

Freeze each fold's originally inner-selected checkpoint; recalibrate only
threshold/rule using that same inner subset. No new epoch choice or Test use.
"""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import draem_v17 as m
import numpy as np
import hw2,optimize_hw2 as v2,unet_v14 as old
from scripts.check_round17 import independent_mask
from scripts.check_round7 import paired
LOW=[.0001,.0003,.001,.003,.01,.03]
def main():
    m.install_test_guard();verified=v2.read(m.OUT/'verification.json');assert verified['passed']
    protocol_path=m.OUT/'expanded_calibration_protocol.json'
    initial=dict(source_sha256=m.sha(__file__),original_verification_sha256=m.sha(m.OUT/'verification.json'),
        lower_thresholds=LOW,existing_thresholds=m.THRESHOLDS,epochs_fixed_by_original_inner_choices=True,
        exploratory_after_original_results=True,neural_training_performed=False,official_test_loaded=False,
        limitation='Follow-up motivated by original inner selections hitting threshold0.05, after original outer results were known. Additional design adaptation; not an independently planned confirmatory experiment. Expanded candidate rules still selected on inner subsets only.')
    if protocol_path.exists():assert v2.read(protocol_path)==initial
    else:hw2.write_json(protocol_path,initial)
    reports={fs:v2.read(m.OUT/'seed42'/f'validation_{fs}.json') for fs in m.FOLD_SEEDS}
    epochs=sorted({f['selections']['draem_inner_selected']['epoch'] for r in reports.values() for f in r['folds']})
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r');tables={};predictions_verified=0
    for epoch in epochs:
        original=v2.read(m.OUT/'seed42'/f'epoch{epoch}_table.json');prob=np.load(m.OUT/'seed42'/f'epoch{epoch}_prob.npy',mmap_mode='r')
        assert hashlib.sha256(np.ascontiguousarray(prob).tobytes()).hexdigest()==original['probability_sha256']
        candidates=[dict(variant=name,threshold=t) for name in ['draem_raw','draem_ellipse'] for t in LOW]
        extra=[]
        for c in candidates:
            counts=[]
            for i,p in enumerate(prob):
                a=m.prediction(p,c);b=independent_mask(p,c);assert np.array_equal(a,b)
                counts.append(list(map(int,v2.direct_metrics(a,truth[i]))));predictions_verified+=1
            extra.append(dict(candidate=c,counts=counts))
        tables[epoch]=original['candidates']+extra
        hw2.write_json(m.OUT/f'expanded_epoch{epoch}_table.json',dict(epoch=epoch,original_probability_sha256=original['probability_sha256'],candidates=extra,source_sha256=m.sha(__file__)))
    experiments=[]
    for fs,report in reports.items():
        counts=np.zeros((350,4),np.int64);baseline=np.zeros_like(counts);folds=[]
        base=v2.read(old.prior.OUT/'baseline'/f'validation_{fs}.json')
        for f in base['folds']:baseline[f['held_out_indices']]=f['held_out_counts']
        for f in report['folds']:
            epoch=f['selections']['draem_inner_selected']['epoch'];inner=f['inner_validation_indices'];fit=f['fitting_indices'];held=f['held_out_indices']
            scored=[]
            for row in tables[epoch]:
                c=np.array(row['counts'],np.int64);scored.append(dict(candidate=row['candidate'],inner_f1=hw2.confusion_metrics(*c[inner].sum(0))['f1']))
            chosen=max(scored,key=lambda x:x['inner_f1']);row=next(r for r in tables[epoch] if r['candidate']==chosen['candidate']);c=np.asarray(row['counts'],np.int64)
            counts[held]=c[held];folds.append(dict(fold=f['fold'],epoch=epoch,candidate=chosen['candidate'],
                inner_candidate_scores=scored,fitting_indices=fit,held_out_indices=held,inner_validation_indices=inner,
                fitting_counts=c[fit].tolist(),held_out_counts=c[held].tolist(),fitting=hw2.confusion_metrics(*c[fit].sum(0)),held_out=hw2.confusion_metrics(*c[held].sum(0))))
        metrics=hw2.confusion_metrics(*counts.sum(0));bm=hw2.confusion_metrics(*baseline.sum(0))
        record=dict(fold_seed=fs,held_out=metrics,baseline_f1=bm['f1'],difference_from_baseline=metrics['f1']-bm['f1'],
            difference_from_original_draem=metrics['f1']-report['out_of_fold']['draem_inner_selected']['f1'],
            paired_baseline_difference_95=paired(baseline,counts),maximum_calibration_minus_held=max(f['fitting']['f1']-f['held_out']['f1'] for f in folds),
            normal_false_images=int((counts[:200,1]>0).sum()),normal_false_pixels=int(counts[:200,1].sum()),folds=folds)
        experiments.append(record);print(dict(expanded_low_threshold_split=fs,f1=metrics['f1'],gain_over_original=record['difference_from_original_draem']),flush=True)
    promising=all(r['difference_from_baseline']>.003 and r['paired_baseline_difference_95'][0]>0 and r['maximum_calibration_minus_held']<.10 and r['normal_false_images']==0 for r in experiments)
    result=dict(passed=True,variant='exploratory_low_threshold_fixed_epoch',experiments=experiments,
        primary_variant_unchanged=True,adopt_candidate=False,requires_independent_initialization_if_promising=promising,
        lower_candidate_predictions_independently_verified=predictions_verified,source_sha256=m.sha(__file__),
        protocol_sha256=m.sha(protocol_path),exploratory_after_original_results=True,official_test_loaded=False,
        official_test_evaluation_rounds=4,limitations=initial['limitation'])
    hw2.write_json(m.OUT/'expanded_calibration.json',result)
if __name__=='__main__':main()

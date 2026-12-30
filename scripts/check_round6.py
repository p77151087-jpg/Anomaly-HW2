"""Audit round-six folds, restored predictions and augmentation; no Test access."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import hashlib
import json
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import bottleneck_hw2 as diag
import roi_hw2 as roi
import roi_residual_hw2 as residual
import overlap_hw2 as overlap

OUT=hw2.RESULTS/'optimization_v6'
EXPERIMENTS=[('CNN Dice','roi_v6/cnn_dice','roi_hw2.py'),
             ('MLP Dice','roi_v6/mlp_dice','roi_hw2.py'),
             ('CNN parameter-dominant','roi_v6/cnn_parameter','roi_hw2.py'),
             ('Bounded residual CNN','roi_residual_v6/bounded_cnn','roi_residual_hw2.py'),
             ('Kernel Dice','overlap_v6/dice','overlap_hw2.py'),
             ('Kernel Dice repeat','overlap_v6/dice_repeat','overlap_hw2.py')]


def paired(a,b):
    rng=np.random.default_rng(51)
    differences=[]
    for _ in range(2000):
        ix=rng.integers(len(a),size=len(a))
        differences.append(hw2.confusion_metrics(*b[ix].sum(0))['f1']-hw2.confusion_metrics(*a[ix].sum(0))['f1'])
    return np.quantile(differences,[.025,.975]).tolist()


def main():
    entries,truth=diag.load()
    summaries=[];comparisons=[];baseline_counts={};restored_count=0
    for name,directory,source in EXPERIMENTS:
        report=v2.read(hw2.RESULTS/directory/'validation.json')
        assert not report['official_test_loaded']
        assert report['source_sha256']==hashlib.sha256((ROOT/source).read_bytes()).hexdigest()
        counts=np.zeros((350,4),np.int64);seen=[]
        seed=report['fold_seed'];oldfile='nested_cv.json' if seed==20261006 else 'nested_repeat.json'
        original=v2.read(multi.OUT/oldfile)
        for f,old in zip(report['folds'],original['folds']):
            fit,held=set(f['fitting_indices']),set(f['held_out_indices'])
            assert len(fit)==280 and len(held)==70 and fit.isdisjoint(held)
            assert f['fitting_indices']==old['fitting_indices'] and f['held_out_indices']==old['held_out_indices']
            innerfit,innerval=set(f['inner_fitting_indices']),set(f['inner_validation_indices'])
            assert innerfit|innerval==fit and innerfit.isdisjoint(innerval)
            for key,parent in [('teacher_cross_fitting',fit),('inner_teacher_cross_fitting',innerfit)]:
                if key in f:
                    teacher_seen=[]
                    for group in f[key]:
                        a,b=set(group['fitting_indices']),set(group['held_out_indices'])
                        assert a|b==parent and a.isdisjoint(b)
                        teacher_seen.extend(b)
                    assert sorted(teacher_seen)==sorted(parent)
            c=np.asarray(f['held_out_counts']);assert c.shape==(70,4)
            assert np.all(c.sum(1)==512*512)
            counts[f['held_out_indices']]=c;seen.extend(f['held_out_indices'])
            assert abs(hw2.confusion_metrics(*c.sum(0))['f1']-f['held_out']['f1'])<1e-12
            if directory.startswith('overlap'):
                models=overlap.restore(v2.read(hw2.RESULTS/directory/f"fold_{f['fold']}.json"))
                if seed not in baseline_counts:baseline_counts[seed]=np.zeros((350,4),np.int64)
                fixed=multi.fit(entries,f['fitting_indices'],diag.BASE)
                for i,expected in zip(f['held_out_indices'],c):
                    clean={'components':entries[i]['components']}
                    predicted=multi.predict(clean,models,diag.BASE)
                    poison={**clean,'label_geometry':{'axes':[-999,999]},'defective':False,'image':'unused'}
                    assert np.array_equal(predicted,multi.predict(poison,models,diag.BASE))
                    assert np.array_equal(v2.direct_metrics(predicted,truth[i]),expected)
                    baseline_counts[seed][i]=v2.direct_metrics(multi.predict(clean,fixed,diag.BASE),truth[i])
                    restored_count+=1
        assert sorted(seen)==list(range(350))
        metric=hw2.confusion_metrics(*counts.sum(0))
        assert abs(metric['f1']-report['out_of_fold']['f1'])<1e-12
        fitting_counts=np.sum([[f['fitting'][k] for k in ('tp','fp','fn','tn')] for f in report['folds']],0)
        summaries.append({'name':name,'directory':directory,'seed':seed,'out_of_fold':metric,
                          'pooled_fitting':hw2.confusion_metrics(*fitting_counts),
                          'selected_epochs':[f['selected_epochs'] for f in report['folds']],
                          'maximum_fold_fit_minus_held':max(f['fitting']['f1']-f['held_out']['f1'] for f in report['folds'])})
        if directory.startswith('overlap'):
            old=np.asarray(v2.read(diag.OUT/('paired_'+oldfile))['old_counts'])
            fixed=baseline_counts[seed]
            comparisons.append({'seed':seed,'round4_nested_f1':hw2.confusion_metrics(*old.sum(0))['f1'],
                                'fixed_baseline_f1':hw2.confusion_metrics(*fixed.sum(0))['f1'],
                                'candidate_f1':metric['f1'],'paired_vs_round4_95':paired(old,counts),
                                'paired_vs_fixed_95':paired(fixed,counts)})
    # Independent geometric check: augmentation must transform base ellipse and mask together.
    torch.manual_seed(917)
    p=torch.tensor([[.35,1.5,.12,-.2,.2],[.7,1.7,-.1,.1,-.3]]).repeat(32,1)
    # Higher-resolution raster isolates transform correctness from 96px aliasing.
    mask=(roi.ellipse_logits(p,384)>0).float()
    _,transformed,newp=residual.augment(mask[:,None].repeat(1,4,1,1),mask,p)
    rendered=roi.ellipse_logits(newp,384)>0
    binary=transformed>.5
    dice=(2*(rendered&binary).sum((1,2))/(rendered.sum((1,2))+binary.sum((1,2)))).numpy()
    assert float(dice.min())>.985, float(dice.min())
    q=p.clone().requires_grad_(True)
    objective=roi.loss(q,(roi.ellipse_logits(p)>0).float(),p[:,:2],torch.full((len(p),),30.),'dice')
    objective.backward();assert torch.isfinite(q.grad).all() and q.grad.abs().sum()>0
    exploration=v2.read(hw2.RESULTS/'patchkernel_v6/exploration.json')
    assert len(exploration['rows'])==7 and not exploration['official_test_loaded']
    files=['roi_hw2.py','overlap_hw2.py','roi_residual_hw2.py','patchkernel_hw2.py','scripts/check_round6.py','scripts/run_round6.py']
    result={'passed':True,'experiments':summaries,'dice_comparisons':comparisons,
            'restored_predictions_verified':restored_count,'augmentation_min_dice':float(dice.min()),
            'finite_dice_gradients':True,'image_grouped_inner_outer_folds_verified':True,
            'cross_fitted_teacher_isolation_verified':True,'prediction_label_independence_verified':True,
            'adopt_candidate':False,'official_test_loaded':False,'official_test_evaluation_rounds':4,
            'decision':'Retain round 4. Kernel Dice is slightly below its fixed baseline in both seeds; patch exploration has no material improvement.',
            'limitations':'Adaptively reused Train validation. Paired image bootstrap excludes cross-fold dependence and repeated method selection uncertainty. No fresh holdout claim.',
            'source_sha256':{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}}
    hw2.write_json(OUT/'verification.json',result)
    fig,ax=plt.subplots(figsize=(9.4,4.2))
    labels=[r['name'] for r in summaries[:5]];x=np.arange(len(labels))
    ax.bar(x-.17,[r['pooled_fitting']['f1'] for r in summaries[:5]],.34,label='Fitting',color='#a47038')
    ax.bar(x+.17,[r['out_of_fold']['f1'] for r in summaries[:5]],.34,label='Held out',color='#326899')
    ax.axhline(comparisons[0]['fixed_baseline_f1'],ls='--',color='#393939',label='Fixed kernel baseline')
    ax.set_xticks(x,labels,rotation=10,ha='right',fontsize=9);ax.set_ylim(.80,.96)
    ax.set_ylabel('Pooled pixel F1');ax.set_title('Round 6: same outer folds (seed 20261006)');ax.legend(loc='lower right')
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round6_validation.png',dpi=170);plt.close(fig)
    print(json.dumps({'passed':True,'comparisons':comparisons,'augmentation_min_dice':float(dice.min())},indent=2),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()

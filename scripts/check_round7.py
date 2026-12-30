"""Verify all round-seven checkpoints and compare identical image folds."""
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
import round4_hw2 as v4
import refine_v7 as new

OUT=new.OUT
NAMES=['width96','width192','width256','width_angle256','no_augmentation']


def paired(a,b):
    rng=np.random.default_rng(51);differences=[]
    for _ in range(2000):
        ix=rng.integers(len(a),size=len(a))
        differences.append(hw2.confusion_metrics(*b[ix].sum(0))['f1']-hw2.confusion_metrics(*a[ix].sum(0))['f1'])
    return np.quantile(differences,[.025,.975]).tolist()


def fold_check(f):
    fitting,held=set(f['fitting_indices']),set(f['held_out_indices'])
    a,b=set(f['inner_fitting_indices']),set(f['inner_validation_indices'])
    assert fitting.isdisjoint(held) and len(fitting)==280 and len(held)==70
    assert a.isdisjoint(b) and a|b==fitting
    for key,parent in [('teacher_cross_fitting',fitting),('inner_teacher_cross_fitting',a)]:
        if key not in f:continue
        seen=[]
        for group in f[key]:
            x,y=set(group['fitting_indices']),set(group['held_out_indices'])
            assert x.isdisjoint(y) and x|y==parent;seen.extend(y)
        assert sorted(seen)==sorted(parent)
    chosen=max(f['inner_history'],key=lambda row:row.get('inner_f1',-1))
    assert f['selected_epochs']==chosen['epoch']


def main():
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    names=NAMES+[p.name for p in sorted(OUT.glob('*_repeat')) if (p/'validation.json').exists()]
    baseline={};summaries=[];allcounts={};verified=0
    for name in names:
        report=v2.read(OUT/name/'validation.json');config=report['config'];seed=report['fold_seed']
        source='augmentation_v7.py' if name=='no_augmentation' else 'refine_v7.py'
        assert report['source_sha256']==hashlib.sha256((ROOT/source).read_bytes()).hexdigest()
        assert not report['official_test_loaded']
        entries,manifest,data,truth=new.load(config.get('size',96))
        reference=v2.read(multi.OUT/('nested_cv.json' if seed==20261006 else 'nested_repeat.json'))
        counts=np.zeros((350,4),np.int64);seen=[]
        if seed not in baseline:
            baseline[seed]=np.zeros((350,4),np.int64)
            for f in reference['folds']:
                models=multi.fit(entries,f['fitting_indices'],diag.BASE)
                for i in f['held_out_indices']:
                    baseline[seed][i]=v2.direct_metrics(multi.predict({'components':entries[i]['components']},models,diag.BASE),truth[i])
        for f,original in zip(report['folds'],reference['folds']):
            fold_check(f)
            assert f['fitting_indices']==original['fitting_indices'] and f['held_out_indices']==original['held_out_indices']
            checkpoint=torch.load(OUT/name/f"fold_{f['fold']}.pt",map_location='cpu',weights_only=False)
            if name=='no_augmentation':
                model=roi.EllipseHead(config['mode'],config['dropout']).to(device)
                model.load_state_dict(checkpoint['state_dict'])
                classifier=multi.fit(entries,f['fitting_indices'],diag.BASE)[1]
                restored,_=roi.evaluate(model,data,manifest,entries,truth,f['held_out_indices'],classifier,device)
            else:
                models=tuple(v4.FrozenEstimator(s) for s in checkpoint['teacher'])
                model=new.WidthHead(config).to(device) if checkpoint['state_dict'] is not None else None
                if model is not None:model.load_state_dict(checkpoint['state_dict'])
                # Inference gets no entry-level label, identifier, or nearest-component match.
                clean=[{'components':e['components']} for e in entries]
                restored,_=new.evaluate(model,data,manifest,clean,truth,f['held_out_indices'],models,device)
            assert np.array_equal(restored,np.asarray(f['held_out_counts'])),(name,f['fold'])
            counts[f['held_out_indices']]=restored;seen.extend(f['held_out_indices']);verified+=len(restored)
            del model;torch.cuda.empty_cache()
        assert sorted(seen)==list(range(350)) and np.all(counts.sum(1)==512*512)
        metric=hw2.confusion_metrics(*counts.sum(0));assert abs(metric['f1']-report['out_of_fold']['f1'])<1e-12
        fitted=hw2.confusion_metrics(*np.sum([[f['fitting'][k] for k in ('tp','fp','fn','tn')] for f in report['folds']],0))
        base=hw2.confusion_metrics(*baseline[seed].sum(0))
        summaries.append({'name':name,'config':config,'seed':seed,'held_out':metric,'fitting':fitted,
            'baseline_f1':base['f1'],'difference':metric['f1']-base['f1'],'paired_bootstrap_95':paired(baseline[seed],counts),
            'selected_epochs':[f['selected_epochs'] for f in report['folds']],
            'maximum_fold_fit_minus_held':max(f['fitting']['f1']-f['held_out']['f1'] for f in report['folds'])})
        allcounts[name]=counts
        print(json.dumps({'verified':name,'f1':metric['f1'],'baseline':base['f1']}),flush=True)
    old=v2.read(roi.OUT/'cnn_dice/validation.json');oldcounts=np.zeros((350,4),np.int64)
    for f in old['folds']:oldcounts[f['held_out_indices']]=f['held_out_counts']
    ablation={'with_augmentation_f1':old['out_of_fold']['f1'],
              'without_augmentation_f1':next(r['held_out']['f1'] for r in summaries if r['name']=='no_augmentation'),
              'paired_difference_95':paired(oldcounts,allcounts['no_augmentation'])}
    diagnosis=v2.read(OUT/'diagnosis.json')
    assert diagnosis['source_sha256']==hashlib.sha256((ROOT/'diagnose_v7.py').read_bytes()).hexdigest()
    assert diagnosis['training_only_not_generalization'] and not diagnosis['official_test_loaded']
    # Zero-initialized correction must preserve the teacher's five parameters.
    test=new.WidthHead(new.DEFAULT).eval()
    base=torch.tensor([[.5,1.8,.1,-.1,.15],[.6,2.,-.1,.2,-.2]])
    value,delta=test(torch.zeros((2,4,192,192)),torch.zeros((2,8)),base)
    assert torch.equal(value,base) and torch.count_nonzero(delta)==0
    for r in summaries:
        if r['name'].endswith('_repeat'):
            first=next(x for x in summaries if x['name']==r['name'].removesuffix('_repeat'))
            r['supports_adoption']=all(x['difference']>.003 and x['paired_bootstrap_95'][0]>0 and x['maximum_fold_fit_minus_held']<.10 for x in (first,r))
    adopt=any(r.get('supports_adoption',False) for r in summaries)
    files=['diagnose_v7.py','refine_v7.py','augmentation_v7.py','scripts/check_round7.py','scripts/run_round7.py']
    result={'passed':True,'experiments':summaries,'augmentation_ablation':ablation,
            'restored_predictions_verified':verified,'zero_correction_preserves_teacher':True,
            'image_grouped_inner_outer_folds_verified':True,'cross_fitted_teacher_isolation_verified':True,
            'adopt_candidate':adopt,'official_test_loaded':False,'official_test_evaluation_rounds':4,
            'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files},
            'limitations':'Repeated method development on the same validation images. Paired image bootstrap excludes fold dependence and adaptive selection uncertainty. Memorization and mask roundtrip are answer-assisted diagnostics.'}
    hw2.write_json(OUT/'verification.json',result)
    fig,ax=plt.subplots(1,2,figsize=(10.8,3.8))
    labels=['96 width','192 width','256 width','256 width + angle']
    for key,title in [('fitting','Fitting'),('held_out','Held out')]:
        ax[0].plot(range(4),[r[key]['f1'] for r in summaries[:4]],'o-',label=title)
    ax[0].axhline(summaries[0]['baseline_f1'],ls='--',color='gray',label='Fixed baseline')
    ax[0].set_xticks(range(4),labels,rotation=12,fontsize=8);ax[0].set_ylim(.85,.96);ax[0].legend(fontsize=8)
    ax[0].set_title('Controlled resolution and correction comparison');ax[0].set_ylabel('Pooled pixel F1')
    ax[1].bar(['Augmented CNN','No augmentation'],[ablation['with_augmentation_f1'],ablation['without_augmentation_f1']],color=['#326899','#a47038'])
    ax[1].set_ylim(.75,.92);ax[1].set_ylabel('Held-out pixel F1');ax[1].set_title('Single-factor augmentation ablation')
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round7_validation.png',dpi=170);plt.close(fig)
    print(json.dumps({'passed':True,'adopt_candidate':adopt,'ablation':ablation,'restored_predictions':verified}),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()

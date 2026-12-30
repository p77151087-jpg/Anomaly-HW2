"""Verify synthetic provenance, transfer controls and image-grouped folds."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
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
import round4_hw2 as v4
import refine_v7 as previous
import synthetic_v8 as synthetic
import transfer_v8 as transfer
from scripts.check_round7 import fold_check,paired

OUT=synthetic.OUT


def example_figure():
    examples=np.load(OUT/'synthetic_examples.npz')
    entries,manifest,data,_=previous.load(192)
    real=[i for i,m in enumerate(manifest) if m['matched']][:4]
    fig,ax=plt.subplots(4,4,figsize=(9,8.2))
    for i,j in enumerate(real):
        images=[examples['patches'][i,3],examples['masks'][i],data['patches'][j,3],data['masks'][j]]
        for k,x in enumerate(images):
            ax[i,k].imshow(x,cmap='gray',vmin=0,vmax=1 if k%2 else max(.25,float(x.max())))
            ax[i,k].axis('off')
    for a,t in zip(ax[0],['Synthetic residual','Precise synthetic support','Real Train residual','Real weak ellipse']):a.set_title(t,fontsize=10)
    fig.suptitle('First four accepted examples / first four real matched candidates',fontsize=11)
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(hw2.RESULTS/'figures/round8_examples.png',dpi=150);plt.close(fig)
    # A compact two-example figure keeps the report readable on one page.
    fig,ax=plt.subplots(2,4,figsize=(9,4.3))
    for i,j in enumerate(real[:2]):
        for k,x in enumerate([examples['patches'][i,3],examples['masks'][i],data['patches'][j,3],data['masks'][j]]):
            ax[i,k].imshow(x,cmap='gray',vmin=0,vmax=1 if k%2 else max(.25,float(x.max())))
            ax[i,k].axis('off')
    for a,t in zip(ax[0],['Synthetic residual','Synthetic support','Real residual','Weak ellipse']):a.set_title(t,fontsize=13)
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round8_examples_report.png',dpi=170);plt.close(fig)


def provenance(device):
    manifest=v2.read(OUT/'synthetic_manifest.json');protocol=v2.read(OUT/'synthetic_protocol.json')
    trained=v2.read(OUT/'pretraining_result.json');history=v2.read(OUT/'pretraining_history.json')
    splits=v2.read(hw2.RESULTS/'splits.json');backgrounds=splits['train_normal']
    assert len(backgrounds)==800 and len(manifest)==protocol['accepted_positive_crops']+protocol['normal_crops']
    assert protocol['source_sha256']==trained['source_sha256']==synthetic.sha(ROOT/'synthetic_v8.py')
    assert trained['checkpoint_sha256']==synthetic.sha(OUT/'pretrained_encoder.pt')
    allowed={r['image'] for r in backgrounds}
    forbidden={r['image'] for k in ('validation_normal','validation_defective','test') for r in splits[k]}
    assert allowed.isdisjoint(forbidden)
    fitting=set(protocol['fitting_background_indices']);held=set(protocol['validation_background_indices'])
    assert fitting.isdisjoint(held) and fitting|held==set(range(800)) and len(held)==80
    x=np.load(synthetic.CACHE/'patches.npy',mmap_mode='r');y=np.load(synthetic.CACHE/'masks.npy',mmap_mode='r')
    assert x.shape==(len(manifest),4,192,192) and y.shape==(len(manifest),192,192)
    for i,m in enumerate(manifest):
        assert m['background_image']==backgrounds[m['background_index']]['image'] and m['background_image'] in allowed
        assert m['synthetic_validation']==(m['background_index'] in held)
        assert np.isfinite(x[i]).all() and np.isfinite(y[i]).all() and y[i].min()>=0 and y[i].max()<=1
        if m['normal']:assert not np.count_nonzero(y[i])
        else:assert y[i].sum()>2
    assert not protocol['official_test_loaded'] and not protocol['real_defect_masks_loaded']
    assert not trained['official_test_loaded'] and not trained['real_defect_masks_loaded']
    selected=max(history,key=lambda h:h['validation']['precise_synthetic_pixel_f1'])
    assert selected['epoch']==trained['best_epoch']
    checkpoint=torch.load(OUT/'pretrained_encoder.pt',map_location='cpu',weights_only=True)
    assert checkpoint['epoch']==trained['best_epoch']
    model=synthetic.Segmenter().to(device);model.load_state_dict(checkpoint['segmenter_state'])
    for key,value in checkpoint['encoder_state'].items():assert torch.equal(model.encoder.state_dict()[key].cpu(),value)
    ix=np.array([i for i,m in enumerate(manifest) if m['synthetic_validation']])
    restored=synthetic.metrics(model,x,y,ix,device)
    assert restored==trained['validation']
    hw2.seed_everything(808);random=synthetic.Segmenter().to(device)
    random_metrics=synthetic.metrics(random,x,y,ix,device)
    changed=sum(not torch.equal(random.encoder.state_dict()[k].cpu(),v) for k,v in checkpoint['encoder_state'].items())
    assert changed>0
    # Every transfer head initially produces exactly the teacher, with matching freeze status.
    for variant in transfer.VARIANTS:
        test=transfer.TransferHead(transfer.CONFIG,variant).eval()
        base=torch.tensor([[.5,1.8,.1,-.1,.15],[.6,2.,-.1,.2,-.2]])
        value,delta=test(torch.zeros((2,4,192,192)),torch.zeros((2,8)),base)
        assert torch.equal(value,base) and not torch.count_nonzero(delta)
        assert all(p.requires_grad==(not variant.endswith('frozen')) for p in test.encoder.parameters())
        if variant.startswith('pretrained'):
            assert all(torch.equal(test.encoder.state_dict()[k],v) for k,v in checkpoint['encoder_state'].items())
    del random,model;torch.cuda.empty_cache()
    return {'backgrounds':800,'fitting_backgrounds':720,'synthetic_validation_backgrounds':80,
            'fitting_backgrounds_with_accepted_crops':len({m['background_index'] for m in manifest if not m['synthetic_validation']}),
            'validation_backgrounds_with_accepted_crops':len({m['background_index'] for m in manifest if m['synthetic_validation']}),
            'accepted_positive_crops':protocol['accepted_positive_crops'],'normal_crops':protocol['normal_crops'],
            'rejected_crops':protocol['rejected'],'best_epoch':trained['best_epoch'],
            'fitting':trained['fitting'],'validation':trained['validation'],'random_encoder_synthetic_validation':random_metrics,
            'changed_encoder_tensors':changed,'background_provenance_and_group_isolation_verified':True,
            'all_transfer_heads_initially_preserve_teacher':True,'synthetic_checkpoint_predictions_restored':True}


def main():
    hw2.seed_everything(808);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    prep=provenance(device)
    entries,manifest,data,truth=previous.load(192)
    clean=[{'components':e['components']} for e in entries]
    clean_manifest=[{k:m[k] for k in ('image_index','component_index')} for m in manifest]
    inference_data={k:data[k] for k in ('patches','features')}
    baseline={};summaries=[];counts_by_name={};verified=0
    pretrain=torch.load(OUT/'pretrained_encoder.pt',map_location='cpu',weights_only=True)
    for seed in (20261006,20261016):
        reference=v2.read(multi.OUT/('nested_cv.json' if seed==20261006 else 'nested_repeat.json'))
        baseline[seed]=np.zeros((350,4),np.int64)
        for f in reference['folds']:
            models=multi.fit(entries,f['fitting_indices'],diag.BASE)
            for i in f['held_out_indices']:
                baseline[seed][i]=v2.direct_metrics(multi.predict(clean[i],models,diag.BASE),truth[i])
        for variant in transfer.VARIANTS:
            name=variant+('' if seed==20261006 else '_repeat')
            report=v2.read(OUT/name/'validation.json')
            assert report['source_sha256']==synthetic.sha(ROOT/'transfer_v8.py')
            assert report['pretrained_checkpoint_sha256']==synthetic.sha(OUT/'pretrained_encoder.pt')
            assert report['config']==transfer.CONFIG and not report['official_test_loaded']
            assert len(report['folds'])==5 and report['fold_seed']==seed and report['variant']==variant
            counts=np.zeros((350,4),np.int64);seen=[]
            for f,original in zip(report['folds'],reference['folds']):
                fold_check(f)
                assert f['fitting_indices']==original['fitting_indices'] and f['held_out_indices']==original['held_out_indices']
                checkpoint=torch.load(OUT/name/f"fold_{f['fold']}.pt",map_location='cpu',weights_only=False)
                assert checkpoint['variant']==variant and checkpoint['config']==transfer.CONFIG
                models=tuple(v4.FrozenEstimator(s) for s in checkpoint['teacher'])
                model=transfer.TransferHead(transfer.CONFIG,variant).to(device) if checkpoint['state_dict'] is not None else None
                assert (model is None)==(f['selected_epochs']==0)
                if model is not None:
                    model.load_state_dict(checkpoint['state_dict'])
                    if variant=='pretrained_frozen':
                        assert all(torch.equal(model.encoder.state_dict()[k].cpu(),v) for k,v in pretrain['encoder_state'].items())
                # Remove all target/match/ID fields from every prediction input.
                restored,_=previous.evaluate(model,inference_data,clean_manifest,clean,truth,f['held_out_indices'],models,device)
                assert np.array_equal(restored,np.asarray(f['held_out_counts'])),(name,f['fold'])
                counts[f['held_out_indices']]=restored;seen.extend(f['held_out_indices']);verified+=len(restored)
                del model;torch.cuda.empty_cache()
            assert sorted(seen)==list(range(350)) and np.all(counts.sum(1)==512*512)
            metric=hw2.confusion_metrics(*counts.sum(0));assert metric==report['out_of_fold']
            fitted=hw2.confusion_metrics(*np.sum([[f['fitting'][k] for k in ('tp','fp','fn','tn')] for f in report['folds']],0))
            base=hw2.confusion_metrics(*baseline[seed].sum(0))
            summaries.append({'name':name,'variant':variant,'seed':seed,'held_out':metric,'fitting':fitted,
                'baseline_f1':base['f1'],'difference':metric['f1']-base['f1'],
                'paired_baseline_difference_95':paired(baseline[seed],counts),
                'selected_epochs':[f['selected_epochs'] for f in report['folds']],
                'inner_last_minus_initial_f1':[f['inner_history'][-1]['inner_f1']-f['inner_history'][0]['inner_f1'] for f in report['folds']],
                'maximum_fold_fit_minus_held':max(f['fitting']['f1']-f['held_out']['f1'] for f in report['folds'])})
            counts_by_name[name]=counts
            print(json.dumps({'verified':name,'f1':metric['f1'],'baseline':base['f1']}),flush=True)
    comparisons=[]
    for mode in ('finetune','frozen'):
        group=[]
        for seed in (20261006,20261016):
            suffix='' if seed==20261006 else '_repeat'
            a='scratch_'+mode+suffix;b='pretrained_'+mode+suffix
            trained=next(r for r in summaries if r['name']==b);random=next(r for r in summaries if r['name']==a)
            row={'mode':mode,'seed':seed,'scratch_f1':random['held_out']['f1'],'pretrained_f1':trained['held_out']['f1'],
                 'difference':trained['held_out']['f1']-random['held_out']['f1'],
                 'paired_difference_95':paired(counts_by_name[a],counts_by_name[b])}
            row['supports_adoption_this_split']=(trained['difference']>.003 and trained['paired_baseline_difference_95'][0]>0
                and trained['maximum_fold_fit_minus_held']<.10 and row['difference']>0 and row['paired_difference_95'][0]>0)
            group.append(row)
        for row in group:row['supports_adoption_both_splits']=all(g['supports_adoption_this_split'] for g in group)
        comparisons.extend(group)
    adopt=any(r['supports_adoption_both_splits'] for r in comparisons)
    files=['synthetic_v8.py','transfer_v8.py','scripts/check_round8.py','scripts/run_round8.py']
    result={'passed':True,'synthetic_pretraining':prep,'experiments':summaries,'matched_controls':comparisons,
            'restored_predictions_verified':verified,'prediction_inputs_stripped_of_labels_verified':True,
            'image_grouped_inner_outer_folds_verified':True,'cross_fitted_teacher_isolation_verified':True,
            'adopt_candidate':adopt,'official_test_loaded':False,'official_test_evaluation_rounds':4,
            'source_sha256':{name:synthetic.sha(ROOT/name) for name in files},
            'checkpoint_sha256':{'pretrained_encoder.pt':synthetic.sha(OUT/'pretrained_encoder.pt')},
            'limitations':'Synthetic support is a different target from real weak ellipses. All 800 backgrounds were used for existing AE training; synthetic holdout only isolates the new encoder fitting. Real validation images are reused across method development. Paired image bootstrap excludes fold dependence and adaptive selection uncertainty. No proof of absence of overfitting.'}
    hw2.write_json(OUT/'verification.json',result)
    fig,ax=plt.subplots(1,2,figsize=(10.6,3.7))
    labels=['Scratch\nfine-tune','Pretrained\nfine-tune','Scratch\nfrozen','Pretrained\nfrozen']
    for i,seed in enumerate((20261006,20261016)):
        rows=[r for r in summaries if r['seed']==seed]
        ax[i].bar(range(4),[r['held_out']['f1'] for r in rows],color=['#8a9099','#326899','#8a9099','#326899'])
        ax[i].axhline(rows[0]['baseline_f1'],ls='--',color='#a47038',label='Fixed kernel baseline')
        ax[i].set_ylim(.88,.915);ax[i].set_xticks(range(4),labels,fontsize=8)
        ax[i].set_title(f'Outer fold seed {seed}');ax[i].set_ylabel('Held-out pooled pixel F1');ax[i].legend(fontsize=8)
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round8_validation.png',dpi=170);plt.close(fig)
    example_figure()
    print(json.dumps({'passed':True,'adopt_candidate':adopt,'restored_predictions':verified,'matched_controls':comparisons}),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()

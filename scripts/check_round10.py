"""Restore aligned encoders and predictions; audit fit-only sampling and labels."""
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
import synthetic_v8 as precise
import weak_synthetic_v9 as weak
import weak_transfer_v9 as control
import aligned_synthetic_v10 as synthetic
import aligned_transfer_v10 as transfer
from scripts.check_round7 import fold_check,paired
from scripts.check_round9 import stored_counts

OUT=synthetic.OUT


def pretrain_check(entries,metadata,indices,path,stage,device):
    directory=path.parent;rule=v2.read(directory/f'{stage}_rule.json')
    report=v2.read(directory/f'{stage}_pretraining.json');selection=v2.read(directory/f'{stage}_selection.json')
    assert rule['real_fitting_indices']==report['real_fitting_indices']==sorted(map(int,indices))
    assert rule['config']==diag.BASE and report['config']==synthetic.PRETRAIN==precise.PRETRAIN
    assert report['source_sha256']==precise.sha(ROOT/'aligned_synthetic_v10.py') and not report['official_test_loaded']
    assert report['checkpoint_sha256']==precise.sha(path)
    assert report['rule_sha256']==precise.sha(directory/f'{stage}_rule.json')
    assert report['selection_sha256']==precise.sha(directory/f'{stage}_selection.json')
    assert report['bank_geometry_sha256']==precise.sha(weak.OUT/'synthetic_geometry.json')
    recomputed=weak.policy(entries,indices)
    exported=[v4.export(m,'classifier' if i==1 else 'regression') for i,m in enumerate(recomputed)]
    assert exported==rule['models']
    permitted=set(indices);restricted=[e if i in permitted else {} for i,e in enumerate(entries)]
    sealed=weak.policy(restricted,indices)
    assert [v4.export(m,'classifier' if i==1 else 'regression') for i,m in enumerate(sealed)]==exported
    assert synthetic.sampling_rule(metadata,recomputed)==selection==synthetic.sampling_rule(metadata,sealed)
    fitting=np.array(selection['groups']['fitting']['evaluation_indices'])
    held=np.array(selection['groups']['validation']['evaluation_indices'])
    assert {metadata[i]['background_index'] for i in fitting}.isdisjoint({metadata[i]['background_index'] for i in held})
    for flag,label in [(False,'fitting'),(True,'validation')]:
        group=selection['groups'][label]
        assert all(metadata[i]['synthetic_validation']==flag for i in group['evaluation_indices'])
        assert len(group['evaluation_indices'])==sum(m['synthetic_validation']==flag for m in metadata)
        assert group['weighted_fraction_above_cutoff']==0
        assert abs(sum(group['positive_probabilities'])-1)<1e-12
        assert sorted(i for i in group['evaluation_indices'] if metadata[i]['normal'])==group['normal_indices']
    y,_=weak.targets(metadata,v4.restore(rule['models']));x=np.load(precise.CACHE/'patches.npy',mmap_mode='r')
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['real_fitting_indices']==sorted(map(int,indices))
    for variant in transfer.VARIANTS:
        head=transfer.TransferHead(transfer.CONFIG,variant,path).eval()
        base=torch.tensor([[.5,1.8,.1,-.1,.15],[.6,2.,-.1,.2,-.2]])
        value,delta=head(torch.zeros((2,4,192,192)),torch.zeros((2,8)),base)
        assert torch.equal(value,base) and not torch.count_nonzero(delta)
        assert all(p.requires_grad==(not variant.endswith('frozen')) for p in head.encoder.parameters())
        assert all(torch.equal(head.encoder.state_dict()[k],v) for k,v in state['encoder_state'].items())
        del head
    selected=max(report['history'],key=lambda h:h['validation']['proxy_synthetic_pixel_f1'])
    assert selected['epoch']==report['best_epoch']==state['epoch']
    model=precise.Segmenter().to(device);model.load_state_dict(state['segmenter_state'])
    assert all(torch.equal(model.encoder.state_dict()[k].cpu(),v) for k,v in state['encoder_state'].items())
    for group,label in [(held,'validation'),(fitting,'fitting')]:
        restored=weak.metrics(model,x,y,group,device)
        for key,value in restored.items():assert abs(value-report[label][key])<1e-7
    reference=np.array(rule['models'][0]['kernel_x'])*np.array(rule['models'][0]['scale'])+np.array(rule['models'][0]['mean'])
    groups={k:{n:v for n,v in g.items() if n not in ('positive_indices','normal_indices','positive_probabilities','evaluation_indices')}
        for k,g in selection['groups'].items()}
    result={'checkpoint':path.relative_to(OUT).as_posix(),'stage':stage,'best_epoch':report['best_epoch'],
        'synthetic_fitting_f1':report['fitting']['proxy_synthetic_pixel_f1'],
        'synthetic_held_f1':report['validation']['proxy_synthetic_pixel_f1'],
        'synthetic_fit_minus_held':report['fitting']['proxy_synthetic_pixel_f1']-report['validation']['proxy_synthetic_pixel_f1'],
        'real_median_component_half_length_px':float(np.median(1/reference[:,-1])),
        'real_median_signed_quadratic_over_length':float(np.median(reference[:,5])),
        'real_loo_distance_95':selection['real_loo_distance_95'],'sampling_groups':groups}
    del model;torch.cuda.empty_cache()
    return result


def figures(rows,pretraining):
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.5))
    for j,seed in enumerate((20261006,20261016)):
        current=[r for r in rows if r['seed']==seed]
        for k,r in enumerate(current):
            axes[j].bar(k*3,r['weak_control_f1'],color='#8a9199')
            axes[j].bar(k*3+1,r['held_out']['f1'],color='#326899')
        axes[j].axhline(current[0]['baseline_f1'],ls='--',color='#a47038',label='Fixed kernel baseline')
        axes[j].set_xticks([0,1,3,4],['Round 9\nfine-tune','Aligned\nfine-tune','Round 9\nfrozen','Aligned\nfrozen'],fontsize=8)
        values=[v for r in current for v in (r['weak_control_f1'],r['held_out']['f1'],r['baseline_f1'])]
        axes[j].set_ylim(min(values)-.008,max(values)+.008);axes[j].set_title(f'Fold seed {seed}')
        axes[j].set_ylabel('Real held-out pooled pixel F1');axes[j].legend(fontsize=8)
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round10_validation.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.4))
    for axis,key,realkey,title in [
        (axes[0],'median_component_half_length_px','real_median_component_half_length_px','Component half length (pixels)'),
        (axes[1],'median_signed_quadratic_over_length','real_median_signed_quadratic_over_length','Signed curvature / half length')]:
        values=[np.median([r['sampling_groups']['fitting']['original_'+key] for r in pretraining]),
                np.median([r['sampling_groups']['fitting']['evaluation_'+key] for r in pretraining]),
                np.median([r[realkey] for r in pretraining])]
        axis.bar(['Original bank','Aligned draws','Real fit'],values,color=['#8a9199','#326899','#a47038'])
        axis.set_title(title,fontsize=11)
    fig.suptitle('Median of 20 fitting-stage medians; diagnostic only',fontsize=11)
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round10_alignment.png',dpi=170);plt.close(fig)


def main():
    hw2.seed_everything(808);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    prior=v2.read(weak.OUT/'verification.json');assert prior['passed']
    for name,value in prior['source_sha256'].items():assert precise.sha(ROOT/name)==value
    protocol=v2.read(OUT/'input_protocol.json');metadata=v2.read(weak.OUT/'synthetic_geometry.json')
    assert protocol['alignment_config']==synthetic.ALIGNMENT and protocol['pretrain_config']==synthetic.PRETRAIN
    assert protocol['source_sha256']==precise.sha(ROOT/'aligned_synthetic_v10.py')
    assert protocol['round9_input_protocol_sha256']==precise.sha(weak.OUT/'input_protocol.json')
    assert protocol['bank_patch_sha256']==precise.sha(precise.CACHE/'patches.npy')
    assert protocol['bank_geometry_sha256']==precise.sha(weak.OUT/'synthetic_geometry.json')
    assert protocol['bank_crops']==len(metadata) and not protocol['official_test_loaded']
    entries,manifest,data,truth=previous.load(192)
    clean=[{'components':e['components']} for e in entries]
    clean_manifest=[{k:m[k] for k in ('image_index','component_index')} for m in manifest]
    inference_data={k:data[k] for k in ('patches','features')}
    rows=[];pretraining=[];checked=set();verified=0
    for seed in (20261006,20261016):
        suffix='' if seed==20261006 else '_repeat'
        reference=v2.read(multi.OUT/('nested_cv.json' if seed==20261006 else 'nested_repeat.json'))
        baseline=np.zeros((350,4),np.int64)
        for f in reference['folds']:
            models=multi.fit(entries,f['fitting_indices'],diag.BASE)
            for i in f['held_out_indices']:baseline[i]=v2.direct_metrics(multi.predict(clean[i],models,diag.BASE),truth[i])
        base=hw2.confusion_metrics(*baseline.sum(0))
        for variant in transfer.VARIANTS:
            name=variant+suffix;report=v2.read(OUT/name/'validation.json')
            assert report['config']==transfer.CONFIG==control.CONFIG and len(report['folds'])==5 and not report['official_test_loaded']
            assert report['source_sha256']==precise.sha(ROOT/'aligned_transfer_v10.py')
            assert report['synthetic_source_sha256']==precise.sha(ROOT/'aligned_synthetic_v10.py')
            assert report['real_trainer_source_sha256']==precise.sha(ROOT/'weak_transfer_v9.py')
            assert report['input_protocol_sha256']==precise.sha(OUT/'input_protocol.json')
            match=v2.read(weak.OUT/report['matched_control']/'validation.json')
            assert match['config']==report['config'] and match['fold_seed']==seed
            counts=stored_counts(report);stage_gaps=[]
            for f,orig,old in zip(report['folds'],reference['folds'],match['folds']):
                fold_check(f)
                for key in ('fitting_indices','held_out_indices','inner_fitting_indices','inner_validation_indices'):
                    assert f[key]==old[key]
                assert f['fitting_indices']==orig['fitting_indices'] and f['held_out_indices']==orig['held_out_indices']
                for stage,indices in [('inner',f['inner_fitting_indices']),('outer',f['fitting_indices'])]:
                    path=OUT/f[f'{stage}_pretraining_checkpoint']
                    assert precise.sha(path)==f[f'{stage}_pretraining_sha256']
                    if path not in checked:
                        pretraining.append(pretrain_check(entries,metadata,indices,path,stage,device));checked.add(path)
                    stage_gaps.append(next(p['synthetic_fit_minus_held'] for p in pretraining if p['checkpoint']==path.relative_to(OUT).as_posix()))
                checkpoint=torch.load(OUT/name/f"fold_{f['fold']}.pt",map_location='cpu',weights_only=False)
                assert checkpoint['variant']==variant and checkpoint['config']==report['config']
                assert checkpoint['pretraining_checkpoint']==f['outer_pretraining_checkpoint']
                encoder_path=OUT/f['outer_pretraining_checkpoint'];models=v4.restore(checkpoint['teacher'])
                model=transfer.TransferHead(transfer.CONFIG,variant,encoder_path).to(device) if checkpoint['state_dict'] is not None else None
                assert (model is None)==(f['selected_epochs']==0)
                if model is not None:
                    model.load_state_dict(checkpoint['state_dict'])
                    if variant.endswith('frozen'):
                        encoder=torch.load(encoder_path,map_location='cpu',weights_only=True)['encoder_state']
                        assert all(torch.equal(model.encoder.state_dict()[k].cpu(),v) for k,v in encoder.items())
                restored,_=previous.evaluate(model,inference_data,clean_manifest,clean,truth,f['held_out_indices'],models,device)
                assert np.array_equal(restored,np.array(f['held_out_counts']))
                verified+=len(restored);del model;torch.cuda.empty_cache()
            metric=report['out_of_fold'];match_counts=stored_counts(match)
            fitted=hw2.confusion_metrics(*np.sum([[f['fitting'][k] for k in ('tp','fp','fn','tn')] for f in report['folds']],0))
            row={'name':name,'variant':variant,'seed':seed,'held_out':metric,'fitting':fitted,
                'baseline_f1':base['f1'],'difference_from_baseline':metric['f1']-base['f1'],
                'paired_baseline_difference_95':paired(baseline,counts),'weak_control_f1':match['out_of_fold']['f1'],
                'difference_from_weak_control':metric['f1']-match['out_of_fold']['f1'],
                'paired_alignment_difference_95':paired(match_counts,counts),
                'selected_epochs':[f['selected_epochs'] for f in report['folds']],
                'maximum_fold_fit_minus_held':max(f['fitting']['f1']-f['held_out']['f1'] for f in report['folds']),
                'maximum_synthetic_fit_minus_held':max(stage_gaps)}
            row['supports_adoption_this_split']=(row['difference_from_baseline']>.003 and row['paired_baseline_difference_95'][0]>0
                and row['maximum_fold_fit_minus_held']<.10 and row['difference_from_weak_control']>0
                and row['paired_alignment_difference_95'][0]>0 and row['maximum_synthetic_fit_minus_held']<.10)
            rows.append(row);print(json.dumps({'verified':name,'f1':metric['f1'],'weak':row['weak_control_f1']}),flush=True)
    assert len(checked)==20 and verified==1400
    for row in rows:row['supports_adoption_both_splits']=all(r['supports_adoption_this_split'] for r in rows if r['variant']==row['variant'])
    adopt=any(r['supports_adoption_both_splits'] for r in rows)
    files=['aligned_synthetic_v10.py','aligned_transfer_v10.py','scripts/check_round10.py','scripts/run_round10.py']
    checkpoints=list(OUT.rglob('*.pt'));assert len(checkpoints)==40
    result={'passed':True,'experiments':rows,'pretraining':pretraining,'adopt_candidate':adopt,
        'restored_predictions_verified':verified,'fold_encoders_verified':len(checked),'bank_crops':len(metadata),
        'fold_only_sampling_and_proxy_rules_verified':True,'background_group_isolation_verified':True,
        'initial_heads_preserve_teacher_verified':True,'matched_real_trainer_verified':True,
        'prediction_inputs_stripped_of_labels_verified':True,'official_test_loaded':False,
        'official_test_evaluation_rounds':4,'source_sha256':{n:precise.sha(ROOT/n) for n in files},
        'checkpoint_sha256':{p.relative_to(OUT).as_posix():precise.sha(p) for p in checkpoints},
        'limitations':'Input support alignment is a constructed diagnostic, not proof of causal improvement or no overfitting. Finite bank resampling lowers diversity. Proxy ellipses inherit teacher bias. Synthetic held backgrounds were already used by AEs. Repeated real validation reuse; paired image bootstrap ignores fold dependence and adaptive selection. No new official Test score.'}
    hw2.write_json(OUT/'verification.json',result);figures(rows,pretraining)
    print(json.dumps({'passed':True,'adopt':adopt,'restored_predictions':verified,'fold_encoders':len(checked)}),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()

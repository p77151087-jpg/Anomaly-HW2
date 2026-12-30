"""Restore fold encoders and predictions; audit weak-target supervision isolation."""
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
import weak_synthetic_v9 as synthetic
import weak_transfer_v9 as transfer
from scripts.check_round7 import fold_check,paired

OUT=synthetic.OUT


def quantiles(x):return np.quantile(x,[.05,.5,.95]).tolist()


def stored_counts(report):
    result=np.zeros((350,4),np.int64);seen=[]
    for f in report['folds']:
        result[f['held_out_indices']]=f['held_out_counts'];seen.extend(f['held_out_indices'])
    assert sorted(seen)==list(range(350))
    assert hw2.confusion_metrics(*result.sum(0))==report['out_of_fold']
    return result


def pretrain_check(entries,metadata,indices,path,stage,device):
    directory=path.parent;rule=v2.read(directory/f'{stage}_rule.json')
    report=v2.read(directory/f'{stage}_pretraining.json')
    assert rule['real_fitting_indices']==report['real_fitting_indices']==sorted(map(int,indices))
    assert rule['config']==diag.BASE and report['config']==synthetic.PRETRAIN==precise.PRETRAIN
    assert not report['official_test_loaded']
    assert report['source_sha256']==precise.sha(ROOT/'weak_synthetic_v9.py')
    assert report['checkpoint_sha256']==precise.sha(path)
    assert report['rule_sha256']==precise.sha(directory/f'{stage}_rule.json')
    assert report['synthetic_geometry_sha256']==precise.sha(OUT/'synthetic_geometry.json')
    recomputed=synthetic.policy(entries,indices)
    exported=[v4.export(m,'classifier' if i==1 else 'regression') for i,m in enumerate(recomputed)]
    assert exported==rule['models']
    # All entries outside the allowed fit can be absent; no held label is accessed.
    permitted=set(indices)
    restricted=[e if i in permitted else {} for i,e in enumerate(entries)]
    sealed=synthetic.policy(restricted,indices)
    assert [v4.export(m,'classifier' if i==1 else 'regression') for i,m in enumerate(sealed)]==exported
    models=v4.restore(rule['models']);y,parameters=synthetic.targets(metadata,models)
    x=np.load(precise.CACHE/'patches.npy',mmap_mode='r')
    held=np.array([i for i,m in enumerate(metadata) if m['synthetic_validation']])
    fitting=np.array([i for i,m in enumerate(metadata) if not m['synthetic_validation']])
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
        restored=synthetic.metrics(model,x,y,group,device)
        for key,value in restored.items():assert abs(value-report[label][key])<1e-7
    positive=np.array([i for i,m in enumerate(metadata) if not m['normal']])
    old_masks=np.load(precise.CACHE/'masks.npy',mmap_mode='r')
    assert all(not y[i].any() for i,m in enumerate(metadata) if m['normal'])
    assert np.all(y[positive].sum((1,2))>0)
    reg=rule['models'][0]
    z=(np.array([multi.inputs(metadata[i]['component'],diag.BASE['form']) for i in positive])-reg['mean'])/reg['scale']
    fitted=np.array(reg['kernel_x'])
    distances=np.sqrt(np.maximum(((z[:,None,:]-fitted[None,:,:])**2).sum(2),0)).min(1)
    in_fit=np.sqrt(np.maximum(((fitted[:,None,:]-fitted[None,:,:])**2).sum(2),0))
    np.fill_diagonal(in_fit,np.inf);cutoff=float(np.quantile(in_fit.min(1),.95))
    feature_names=['short_over_length','quadratic_curvature_over_length','cubic_curvature_over_length',
        'curve_range_over_length','local_width_over_length','signed_quadratic_over_length',
        'signed_cubic_over_length','inverse_length']
    source=fitted*np.array(reg['scale'])+np.array(reg['mean'])
    generated=z*np.array(reg['scale'])+np.array(reg['mean'])
    summary={'checkpoint':path.relative_to(OUT).as_posix(),'stage':stage,'real_fitting_defects':len(fitted),
        'best_epoch':report['best_epoch'],'synthetic_fitting_f1':report['fitting']['proxy_synthetic_pixel_f1'],
        'synthetic_held_f1':report['validation']['proxy_synthetic_pixel_f1'],
        'proxy_area_over_precise_support_quantiles':quantiles(y[positive].sum((1,2))/old_masks[positive].sum((1,2))),
        'synthetic_nearest_standardized_feature_distance_quantiles':quantiles(distances),
        'real_fitting_leave_one_out_distance_95':cutoff,
        'synthetic_fraction_above_real_fitting_distance_95':float(np.mean(distances>cutoff)),
        'input_feature_quantiles_05_50_95':{name:{'real_fitting':quantiles(source[:,j]),
            'synthetic_positive':quantiles(generated[:,j])} for j,name in enumerate(feature_names)}}
    del model;torch.cuda.empty_cache()
    return summary


def figures(rows,pretraining):
    fig,ax=plt.subplots(1,2,figsize=(10.3,3.5))
    for j,seed in enumerate((20261006,20261016)):
        current=[r for r in rows if r['seed']==seed]
        for k,r in enumerate(current):
            ax[j].bar(k*3,r['precise_control_f1'],color='#888f99',width=.75)
            ax[j].bar(k*3+1,r['held_out']['f1'],color='#326899',width=.75)
        ax[j].axhline(current[0]['baseline_f1'],ls='--',color='#a47038',label='Fixed kernel baseline')
        ax[j].set_xticks([0,1,3,4],['Precise\nfine-tune','Weak\nfine-tune','Precise\nfrozen','Weak\nfrozen'],fontsize=8)
        values=[v for r in current for v in (r['precise_control_f1'],r['held_out']['f1'],r['baseline_f1'])]
        ax[j].set_ylim(min(values)-.008,max(values)+.008);ax[j].set_title(f'Fold seed {seed}')
        ax[j].set_ylabel('Real held-out pooled pixel F1');ax[j].legend(fontsize=8)
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round9_validation.png',dpi=170);plt.close(fig)
    ex=np.load(OUT/'synthetic_examples.npz')
    fig,ax=plt.subplots(2,3,figsize=(8,5))
    for i in range(2):
        for j,a in enumerate([ex['patches'][i,3],ex['precise_masks'][i],ex['proxy_masks'][i]]):
            ax[i,j].imshow(a,cmap='gray');ax[i,j].axis('off')
    for a,t in zip(ax[0],['Synthetic residual','Precise support','Fold-fit proxy ellipse']):a.set_title(t,fontsize=11)
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round9_examples.png',dpi=170);plt.close(fig)


def main():
    hw2.seed_everything(808);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    old_verified=v2.read(precise.OUT/'verification.json');assert old_verified['passed']
    for name,value in old_verified['source_sha256'].items():assert precise.sha(ROOT/name)==value
    protocol=v2.read(OUT/'input_protocol.json');metadata=v2.read(OUT/'synthetic_geometry.json')
    old_manifest=v2.read(precise.OUT/'synthetic_manifest.json')
    assert [{k:v for k,v in m.items() if k!='component'} for m in metadata]==old_manifest
    assert protocol['verified_identical_crops']==len(old_manifest) and not protocol['official_test_loaded']
    assert protocol['source_sha256'] in {precise.sha(ROOT/'weak_synthetic_v9.py'),precise.sha(ROOT/'weak_replay_v9.py')}
    for key,path in [('round8_patch_sha256',precise.CACHE/'patches.npy'),
                     ('round8_precise_mask_sha256',precise.CACHE/'masks.npy'),
                     ('round8_manifest_sha256',precise.OUT/'synthetic_manifest.json'),
                     ('geometry_sha256',OUT/'synthetic_geometry.json')]:assert protocol[key]==precise.sha(path)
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
            assert report['config']==transfer.CONFIG and len(report['folds'])==5 and not report['official_test_loaded']
            assert report['source_sha256']==precise.sha(ROOT/'weak_transfer_v9.py')
            assert report['synthetic_source_sha256']==precise.sha(ROOT/'weak_synthetic_v9.py')
            assert report['input_protocol_sha256']==precise.sha(OUT/'input_protocol.json')
            control=v2.read(precise.OUT/report['matched_control']/'validation.json')
            assert control['config']==report['config'] and control['fold_seed']==seed
            counts=stored_counts(report)
            for f,orig,match in zip(report['folds'],reference['folds'],control['folds']):
                fold_check(f)
                for key in ('fitting_indices','held_out_indices','inner_fitting_indices','inner_validation_indices'):
                    assert f[key]==match[key]
                assert f['fitting_indices']==orig['fitting_indices'] and f['held_out_indices']==orig['held_out_indices']
                for stage,indices in [('inner',f['inner_fitting_indices']),('outer',f['fitting_indices'])]:
                    path=OUT/f[f'{stage}_pretraining_checkpoint']
                    assert precise.sha(path)==f[f'{stage}_pretraining_sha256']
                    if path not in checked:
                        pretraining.append(pretrain_check(entries,metadata,indices,path,stage,device));checked.add(path)
                checkpoint=torch.load(OUT/name/f"fold_{f['fold']}.pt",map_location='cpu',weights_only=False)
                assert checkpoint['variant']==variant and checkpoint['config']==report['config']
                encoder_path=OUT/f['outer_pretraining_checkpoint']
                assert checkpoint['pretraining_checkpoint']==f['outer_pretraining_checkpoint']
                models=v4.restore(checkpoint['teacher'])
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
            metric=report['out_of_fold'];precise_counts=stored_counts(control)
            fitted=hw2.confusion_metrics(*np.sum([[f['fitting'][k] for k in ('tp','fp','fn','tn')] for f in report['folds']],0))
            row={'name':name,'variant':variant,'seed':seed,'held_out':metric,'fitting':fitted,
                'baseline_f1':base['f1'],'difference_from_baseline':metric['f1']-base['f1'],
                'paired_baseline_difference_95':paired(baseline,counts),
                'precise_control_f1':control['out_of_fold']['f1'],
                'difference_from_precise_control':metric['f1']-control['out_of_fold']['f1'],
                'paired_target_alignment_difference_95':paired(precise_counts,counts),
                'selected_epochs':[f['selected_epochs'] for f in report['folds']],
                'maximum_fold_fit_minus_held':max(f['fitting']['f1']-f['held_out']['f1'] for f in report['folds'])}
            row['supports_adoption_this_split']=(row['difference_from_baseline']>.003 and row['paired_baseline_difference_95'][0]>0
                and row['maximum_fold_fit_minus_held']<.10 and row['difference_from_precise_control']>0
                and row['paired_target_alignment_difference_95'][0]>0)
            rows.append(row);print(json.dumps({'verified':name,'f1':metric['f1'],'precise':row['precise_control_f1']}),flush=True)
    assert len(checked)==20 and verified==1400
    for row in rows:row['supports_adoption_both_splits']=all(r['supports_adoption_this_split'] for r in rows if r['variant']==row['variant'])
    adopt=any(r['supports_adoption_both_splits'] for r in rows)
    files=['weak_synthetic_v9.py','weak_transfer_v9.py','weak_replay_v9.py','scripts/check_round9.py','scripts/run_round9.py']
    result={'passed':True,'experiments':rows,'pretraining':pretraining,
        'adopt_candidate':adopt,'restored_predictions_verified':verified,'fold_encoders_verified':len(checked),
        'identical_round8_synthetic_crops_verified':len(metadata),'fold_only_proxy_rules_verified':True,
        'initial_heads_preserve_teacher_verified':True,'matched_freeze_status_verified':True,
        'prediction_inputs_stripped_of_labels_verified':True,'official_test_loaded':False,
        'official_test_evaluation_rounds':4,'source_sha256':{n:precise.sha(ROOT/n) for n in files},
        'checkpoint_sha256':{p.relative_to(OUT).as_posix():precise.sha(p) for p in checked},
        'limitations':'Proxy ellipses inherit the existing teacher bias. Real labels supervise each proxy rule. The synthetic held backgrounds were previously used by the AEs. Same real validation images reused during development; paired image bootstrap ignores fold dependence and adaptive selection. No proof of absence of overfitting; no new official Test score.'}
    hw2.write_json(OUT/'verification.json',result);figures(rows,pretraining)
    print(json.dumps({'passed':True,'adopt':adopt,'restored_predictions':verified,'fold_encoders':len(checked)}),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=4):main()

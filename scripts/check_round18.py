"""Restore every joint checkpoint and independently audit counts/selections."""
from pathlib import Path
import sys,hashlib,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import draem_v18 as new
import numpy as np,torch
import hw2,optimize_hw2 as v2
from scripts.check_round17 import independent_mask
from sklearn.model_selection import StratifiedKFold,train_test_split
from scripts.check_round7 import paired

def direct_counts(p,t):
    p=np.asarray(p,bool);t=np.asarray(t,bool)
    return np.array([np.count_nonzero(p&t),np.count_nonzero(p&~t),np.count_nonzero(~p&t),np.count_nonzero(~p&~t)],np.int64)

def metric(c):
    tp,fp,fn,tn=map(int,c);d=2*tp+fp+fn
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else 0.,
        recall=tp/(tp+fn) if tp+fn else 0.,f1=2*tp/d if d else 0.,iou=tp/(tp+fp+fn) if tp+fp+fn else 0.,accuracy=(tp+tn)/(tp+fp+fn+tn))

def main():
    new.base.install_test_guard();torch.set_num_threads(4);protocol=new.prepare()
    seeds=[42]+([123] if v2.read(new.OUT/'repeat_gate.json')['repeat_seed123'] else [])
    splits=v2.read(hw2.RESULTS/'splits.json');train=splits['train_normal'];records=splits['validation_normal']+splits['validation_defective']
    assert len(train)==800 and len(records)==350 and all(not x['defective'] and x['mask'] is None for x in train)
    assert [x['image'] for x in train]==protocol['training_images']
    assert [x['image'] for x in records]==protocol['validation_images']
    assert set(protocol['training_images']).isdisjoint(protocol['validation_images'])
    for n,d in protocol['official_source_manifest']['sha256'].items():assert new.base.sha(ROOT/'reference/draem_official'/n)==d
    for n,d in protocol['source_cache_sha256'].items():assert new.base.sha(v2.CACHE/n)==d
    for n,d in protocol['original_ae_sha256'].items():assert new.base.sha(hw2.RESULTS/n)==d
    for n,d in protocol['prior_unet_sha256'].items():assert new.base.sha(hw2.RESULTS/n)==d
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r');summaries=[];hashes={};candidate_images=0;candidate_tables=0;normals=[];synthesis=[];all_counts={}
    labels=np.r_[np.zeros(200,int),np.ones(150,int)]
    for seed in seeds:
        initials=[];common=[];inputs={};tables=[]
        for arm in new.ARMS:
            dest=new.directory(arm,seed);history=v2.read(dest/'history.json');initials.append(history['initial_parameters_sha256'])
            assert history['epochs']==100 and history['gradient_steps']==3200 and len(history['history'])==100
            assert history['source_sha256']==new.base.sha(ROOT/'draem_v18.py')
            assert history['initial_parameters_sha256']!=history['final_parameters_sha256']
            common.append([r['common_sampling_sha256'] for r in history['history']]);inputs[arm]=[r['input_sha256'] for r in history['history']]
            assert [r['epoch'] for r in history['history']]==list(range(1,101))
            for epoch in new.EPOCHS:
                path=dest/f'epoch{epoch}.pt';checkpoint=torch.load(path,map_location='cpu',weights_only=False)
                assert checkpoint['source_sha256']==new.base.sha(ROOT/'draem_v18.py')
                assert checkpoint['input_protocol_sha256']==new.base.sha(new.OUT/'input_protocol.json')
                assert checkpoint['training_images']==protocol['training_images'] and checkpoint['config']==new.CONFIG
                assert (checkpoint['arm'],checkpoint['seed'],checkpoint['epoch'])==(arm,seed,epoch)
                assert checkpoint['initial_parameters_sha256']==history['initial_parameters_sha256']
                assert all(torch.isfinite(t).all() for role in ['reconstruction','segmentation'] for t in checkpoint[role].values())
                r,s=new.base.models(seed);assert sum(p.numel() for p in r.parameters())==69048579 and sum(p.numel() for p in s.parameters())==28374146
                assert new.base.parameter_digest(r,s)==history['initial_parameters_sha256']
                r.load_state_dict(checkpoint['reconstruction']);s.load_state_dict(checkpoint['segmentation']);del checkpoint
                prob,mse=new.base.probabilities(r,s,records);saved=v2.read(dest/f'epoch{epoch}_table.json')
                assert saved['probability_sha256']==hashlib.sha256(prob.tobytes()).hexdigest()
                cache=np.load(dest/f'epoch{epoch}_prob.npy',mmap_mode='r');assert np.array_equal(cache,prob);del cache
                assert np.array_equal(mse[:200],saved['normal_validation_mse'])
                assert [x['candidate'] for x in saved['candidates']]==new.base.candidate_list('draem_inner_selected')
                for row in saved['candidates']:
                    c=np.array([direct_counts(independent_mask(p,row['candidate']),truth[i]) for i,p in enumerate(prob)])
                    assert np.array_equal(c,row['counts']),(arm,seed,epoch,row['candidate'])
                    candidate_images+=350;candidate_tables+=1
                assert new.base.sha(path)==saved['checkpoint_sha256'];hashes[path.relative_to(new.OUT).as_posix()]=new.base.sha(path)
                tables.append(saved)
                if epoch==100:
                    assert new.base.parameter_digest(r,s)==history['final_parameters_sha256']
                    fit=new.normal_mse(r,train);held=new.normal_mse(r,splits['validation_normal']);normal=v2.read(dest/'normal_reconstruction.json')
                    assert np.array_equal(fit,normal['train_mse']) and np.array_equal(held,normal['held_mse'])
                    assert float(fit.mean())==normal['train_mean'] and float(held.mean())==normal['held_mean']
                    assert float(held.mean()/fit.mean()-1)==normal['relative_gap'];normals.append(dict(arm=arm,seed=seed,**normal))
                    saved_syn=v2.read(dest/'synthetic_diagnosis.json');rebuilt_syn=new.synthetic_diagnosis(r,s,seed,arm,splits)
                    assert saved_syn==rebuilt_syn;synthesis.append(dict(arm=arm,seed=seed,**saved_syn))
                del r,s,prob;torch.cuda.empty_cache()
                print(dict(restored_arm=arm,seed=seed,epoch=epoch,candidate_predictions=candidate_images),flush=True)
        assert len(set(initials))==1 and all(x==common[0] for x in common)
        assert inputs['perlin_exact']==inputs['perlin_ellipse'] and inputs['crack_exact']==inputs['crack_ellipse']
        assert inputs['perlin_exact']!=inputs['crack_exact']
        for fs in new.base.FOLD_SEEDS:
            report=v2.read(new.OUT/f'validation_seed{seed}_{fs}.json');prior_path=new.base.old.prior.OUT/'baseline'/f'validation_{fs}.json'
            assert new.base.sha(prior_path)==protocol['baseline_sha256'][str(fs)]
            prior=v2.read(prior_path);baseline=np.zeros((350,4),np.int64)
            for f in prior['folds']:baseline[f['held_out_indices']]=f['held_out_counts']
            folds=list(StratifiedKFold(5,shuffle=True,random_state=fs).split(np.arange(350),labels));pooled={n:np.zeros_like(baseline) for n in new.ARMS+['inner_selected']}
            for f,(fit,held),reference in zip(report['folds'],folds,prior['folds']):
                a,b=train_test_split(fit,test_size=.25,random_state=fs+f['fold'],stratify=labels[fit])
                assert fit.tolist()==f['fitting_indices']==reference['fitting_indices'] and held.tolist()==f['held_out_indices']==reference['held_out_indices']
                assert a.tolist()==f['inner_fitting_indices'] and b.tolist()==f['inner_validation_indices']
                for name in new.ARMS+['inner_selected']:
                    selected=f['selections'][name];choices=[]
                    for t in tables:
                        if name!='inner_selected' and t['arm']!=name:continue
                        for row in t['candidates']:
                            c=np.array(row['counts']);choices.append(dict(arm=t['arm'],epoch=t['epoch'],candidate=row['candidate'],f1=metric(c[b].sum(0))['f1']))
                    assert choices==selected['inner_candidate_scores'];best=max(choices,key=lambda x:x['f1'])
                    assert all(best[k]==selected[k] for k in best)
                    t=next(t for t in tables if t['arm']==best['arm'] and t['epoch']==best['epoch'])
                    c=np.array(next(r for r in t['candidates'] if r['candidate']==best['candidate'])['counts'])
                    assert np.array_equal(c[b],selected['inner_counts']) and np.array_equal(c[fit],selected['fitting_counts']) and np.array_equal(c[held],selected['held_out_counts'])
                    assert metric(c[fit].sum(0))==selected['fitting'] and metric(c[held].sum(0))==selected['held_out']
                    pooled[name][held]=c[held]
            for name,c in pooled.items():
                m=metric(c.sum(0));assert m==report['out_of_fold'][name]
                all_counts[seed,fs,name]=c
                summaries.append(dict(arm=name,training_seed=seed,fold_seed=fs,held_out=m,baseline_f1=metric(baseline.sum(0))['f1'],
                    difference=m['f1']-metric(baseline.sum(0))['f1'],paired_baseline_difference_95=paired(baseline,c),
                    maximum_calibration_minus_held=max(f['selections'][name]['fitting']['f1']-f['selections'][name]['held_out']['f1'] for f in report['folds']),
                    normal_false_images=int((c[:200,1]>0).sum()),baseline_normal_false_images=int((baseline[:200,1]>0).sum()),
                    selections=[{k:f['selections'][name][k] for k in ['arm','epoch','candidate']} for f in report['folds']]))
        assert [x for x in summaries if x['training_seed']==seed]==new.summarize(seed)
    gate=v2.read(new.OUT/'repeat_gate.json');assert gate['rows']==[x for x in summaries if x['training_seed']==42]
    primary=[x for x in summaries if x['arm']=='inner_selected']
    adopt=len(seeds)==2 and all(x['difference']>.003 and x['paired_baseline_difference_95'][0]>0 and x['maximum_calibration_minus_held']<.10 and x['normal_false_images']<=x['baseline_normal_false_images'] for x in primary)
    effects=[]
    for seed in seeds:
        for fs in new.base.FOLD_SEEDS:
            for control,candidate in [('perlin_exact','perlin_ellipse'),('crack_exact','crack_ellipse'),('perlin_exact','crack_exact'),('perlin_ellipse','crack_ellipse')]:
                a=all_counts[seed,fs,control];b=all_counts[seed,fs,candidate]
                effects.append(dict(seed=seed,fold_seed=fs,control=control,candidate=candidate,
                    difference=metric(b.sum(0))['f1']-metric(a.sum(0))['f1'],paired_95=paired(a,b)))
    result=dict(passed=True,adopt_candidate=adopt,experiments=summaries,paired_factor_comparisons=effects,
        complete_joint_training=True,official_full_width_networks=True,neural_initializations=seeds,
        checkpoint_count=len(hashes),candidate_predictions_restored=candidate_images,candidate_tables_verified=candidate_tables,
        checkpoint_sha256=hashes,source_sha256=protocol['source_sha256'],input_protocol_sha256=new.base.sha(new.OUT/'input_protocol.json'),
        matched_initial_parameters_and_all_common_sampling_hashes=True,exact_and_ellipse_input_pairs_identical=True,
        independent_dense_masks_and_original_inner_outer_folds_verified=True,normal_reconstruction=normals,synthetic_diagnosis=synthesis,
        official_sources_and_prior_weights_unchanged=True,preflight=v2.read(ROOT/'qa/round18_preflight.json'),
        repeat_gate=gate,official_test_loaded=False,official_test_evaluation_rounds=4,limitations=protocol['limitations'])
    hw2.write_json(new.OUT/'verification.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8.2,4.6));x=np.arange(5);names=new.ARMS+['inner_selected']
    for k,fs in enumerate(new.base.FOLD_SEEDS):
        rows=[next(r for r in summaries if r['training_seed']==42 and r['fold_seed']==fs and r['arm']==n) for n in names]
        ax.bar(x+(k-.5)*.34,[r['held_out']['f1'] for r in rows],width=.34,label=f'Split {fs}')
        ax.axhline(rows[0]['baseline_f1'],ls='--',lw=1,color='black')
    ax.set_xticks(x,['Perlin exact','Perlin ellipse','Crack exact','Crack ellipse','Inner selected']);ax.tick_params(axis='x',labelrotation=12)
    ax.set_ylim(0,1);ax.set_ylabel('Held-out pixel F1');ax.legend();fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round18_ablation.png',dpi=180);plt.close(fig)
    print(json.dumps(dict(passed=True,adopt_candidate=adopt,checkpoint_count=len(hashes),primary=[r['held_out']['f1'] for r in primary])),flush=True)

if __name__=='__main__':main()

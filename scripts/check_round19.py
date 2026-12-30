"""Restore new weights and independently audit counts, folds and RGB pairing."""
from pathlib import Path
import sys,hashlib,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import draem_v19 as new
import numpy as np,torch
import hw2,optimize_hw2 as v2
from scripts.check_round18 import direct_counts,metric
from scripts.check_round17 import independent_mask
from scripts.check_round7 import paired
from sklearn.model_selection import StratifiedKFold,train_test_split


def main():
    new.base.install_test_guard();torch.set_num_threads(4);new.parent.cv2.setNumThreads(1)
    protocol=new.prepare();gate=v2.read(new.OUT/'repeat_gate.json');seeds=[42]+([123] if gate['repeat_seed123'] else [])
    splits=v2.read(hw2.RESULTS/'splits.json');train=splits['train_normal'];records=splits['validation_normal']+splits['validation_defective']
    assert [x['image'] for x in train]==protocol['training_images'] and [x['image'] for x in records]==protocol['validation_images']
    assert set(protocol['training_images']).isdisjoint(protocol['validation_images']) and all(not x['defective'] and x['mask'] is None for x in train)
    for n,d in protocol['official_source_manifest']['sha256'].items():assert new.base.sha(ROOT/'reference/draem_official'/n)==d
    assert new.base.sha(new.base.CACHE/'dtd_manifest.json')==protocol['dtd_manifest_sha256']
    for n,d in protocol['source_cache_sha256'].items():assert new.base.sha(v2.CACHE/n)==d
    for key in ['original_ae_sha256','prior_unet_sha256']:
        for n,d in protocol[key].items():assert new.base.sha(hw2.RESULTS/n)==d
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r');hashes={};restored=0;predictions=0;tables_verified=0;normals=[];synthetic=[];cross_color=[];summary=[]
    labels=np.r_[np.zeros(200,int),np.ones(150,int)]
    for seed in seeds:
        histories={arm:v2.read(new.directory(arm,seed)/'history.json') for arm in new.ARMS}
        rgb,gray=histories['rgb'],histories['gray']
        assert rgb['initial_parameters_sha256']==gray['initial_parameters_sha256']
        for arm,h in histories.items():
            assert h['epochs']==100 and h['gradient_steps']==3200 and len(h['history'])==100
            assert h['initial_parameters_sha256']!=h['final_parameters_sha256']
            assert h['source_sha256']==new.base.sha(ROOT/('draem_v18.py' if arm=='rgb' and seed==42 else 'draem_v19.py'))
        for a,b in zip(rgb['history'],gray['history']):
            assert a['epoch']==b['epoch']
            assert a['common_sampling_sha256']==b['common_sampling_sha256'] and a['target_sha256']==b['target_sha256']
            assert a['input_sha256']==b['reference_rgb_input_sha256']
        assert rgb['history'][-1]['input_sha256']!=gray['history'][-1]['input_sha256']
        tables=[]
        for arm in new.ARMS:
            dest=new.directory(arm,seed)
            for epoch in new.EPOCHS:
                path=dest/f'epoch{epoch}.pt';saved=v2.read(dest/f'epoch{epoch}_table.json')
                assert new.base.sha(path)==saved['checkpoint_sha256']
                reused=arm=='rgb' and seed==42
                if reused:
                    old=v2.read(new.parent.OUT/'verification.json')
                    assert old['checkpoint_sha256'][path.relative_to(new.parent.OUT).as_posix()]==saved['checkpoint_sha256']
                    prob=np.load(dest/f'epoch{epoch}_prob.npy')
                else:
                    ck=torch.load(path,map_location='cpu',weights_only=False)
                    assert ck['source_sha256']==new.base.sha(ROOT/'draem_v19.py') and ck['config']==new.CONFIG
                    assert ck['input_protocol_sha256']==new.base.sha(new.OUT/'input_protocol.json') and ck['training_images']==protocol['training_images']
                    assert (ck['arm'],ck['seed'],ck['epoch'])==(arm,seed,epoch)
                    assert ck['initial_parameters_sha256']==histories[arm]['initial_parameters_sha256']
                    assert all(torch.isfinite(t).all() for role in ['reconstruction','segmentation'] for t in ck[role].values())
                    r,s=new.base.models(seed);assert new.base.parameter_digest(r,s)==histories[arm]['initial_parameters_sha256']
                    assert sum(p.numel() for p in r.parameters())==69048579 and sum(p.numel() for p in s.parameters())==28374146
                    r.load_state_dict(ck['reconstruction']);s.load_state_dict(ck['segmentation']);del ck
                    prob,mse=new.base.probabilities(r,s,records);cache=np.load(dest/f'epoch{epoch}_prob.npy',mmap_mode='r')
                    assert np.array_equal(cache,prob) and np.array_equal(mse[:200],saved['normal_validation_mse']);del cache
                    restored+=1;hashes[path.relative_to(new.OUT).as_posix()]=saved['checkpoint_sha256']
                assert np.isfinite(prob).all() and saved['probability_sha256']==hashlib.sha256(prob.tobytes()).hexdigest()
                assert [x['candidate'] for x in saved['candidates']]==new.base.candidate_list('draem_inner_selected')
                for row in saved['candidates']:
                    c=np.array([direct_counts(independent_mask(p,row['candidate']),truth[i]) for i,p in enumerate(prob)])
                    assert np.array_equal(c,row['counts']),(arm,seed,epoch,row['candidate']);predictions+=350;tables_verified+=1
                tables.append(dict(saved,arm=arm))
                if epoch==100:
                    if reused:
                        ck=torch.load(path,map_location='cpu',weights_only=False);r,s=new.base.models(seed)
                        r.load_state_dict(ck['reconstruction']);s.load_state_dict(ck['segmentation']);del ck
                    assert new.base.parameter_digest(r,s)==histories[arm]['final_parameters_sha256']
                    normal=v2.read(dest/'normal_reconstruction.json')
                    if not reused:
                        fit=new.parent.normal_mse(r,train);held=new.parent.normal_mse(r,splits['validation_normal'])
                        assert np.array_equal(fit,normal['train_mse']) and np.array_equal(held,normal['held_mse'])
                        assert float(fit.mean())==normal['train_mean'] and float(held.mean())==normal['held_mean']
                        assert float(held.mean()/fit.mean()-1)==normal['relative_gap']
                    normals.append(dict(arm=arm,seed=seed,**normal))
                    syn=new.synthetic_diagnosis(r,s,seed,arm,splits);assert syn==v2.read(dest/'synthetic_diagnosis.json')
                    synthetic.append(dict(arm=arm,seed=seed,**syn))
                    opposite='gray' if arm=='rgb' else 'rgb'
                    cross=new.synthetic_diagnosis(r,s,seed,opposite,splits)
                    assert [x['mask_sha256'] for x in cross['groups']]==[x['mask_sha256'] for x in syn['groups']]
                    cross_color.append(dict(model_arm=arm,input_color=opposite,seed=seed,**cross))
                if not reused or epoch==100:
                    del r,s;torch.cuda.empty_cache()
                del prob
                print(dict(verified_arm=arm,seed=seed,epoch=epoch,reused_previously_restored_checkpoint=reused,candidate_predictions=predictions),flush=True)
        for fs in new.base.FOLD_SEEDS:
            report=v2.read(new.OUT/f'validation_seed{seed}_{fs}.json');prior_path=new.base.old.prior.OUT/'baseline'/f'validation_{fs}.json'
            assert new.base.sha(prior_path)==protocol['baseline_sha256'][str(fs)]
            prior=v2.read(prior_path);baseline=np.zeros((350,4),np.int64);pooled={arm:np.zeros_like(baseline) for arm in new.ARMS}
            for f in prior['folds']:baseline[f['held_out_indices']]=f['held_out_counts']
            folds=list(StratifiedKFold(5,shuffle=True,random_state=fs).split(np.arange(350),labels))
            for f,(fit,held),ref in zip(report['folds'],folds,prior['folds']):
                a,b=train_test_split(fit,test_size=.25,random_state=fs+f['fold'],stratify=labels[fit])
                assert fit.tolist()==f['fitting_indices']==ref['fitting_indices'] and held.tolist()==f['held_out_indices']==ref['held_out_indices']
                assert a.tolist()==f['inner_fitting_indices'] and b.tolist()==f['inner_validation_indices']
                for arm in new.ARMS:
                    selected=f['selections'][arm];scores=[]
                    for t in tables:
                        if t['arm']!=arm:continue
                        for row in t['candidates']:
                            c=np.array(row['counts']);scores.append(dict(arm=arm,epoch=t['epoch'],candidate=row['candidate'],f1=metric(c[b].sum(0))['f1']))
                    assert scores==selected['inner_candidate_scores'];best=max(scores,key=lambda x:x['f1'])
                    assert all(best[k]==selected[k] for k in best)
                    t=next(t for t in tables if t['arm']==arm and t['epoch']==best['epoch'])
                    c=np.array(next(row for row in t['candidates'] if row['candidate']==best['candidate'])['counts'])
                    assert np.array_equal(c[b],selected['inner_counts']) and np.array_equal(c[fit],selected['fitting_counts']) and np.array_equal(c[held],selected['held_out_counts'])
                    assert metric(c[fit].sum(0))==selected['fitting'] and metric(c[held].sum(0))==selected['held_out']
                    assert selected['checkpoint_sha256']==t['checkpoint_sha256'];pooled[arm][held]=c[held]
            split_rows=[]
            for arm,c in pooled.items():
                m=metric(c.sum(0));assert m==report['out_of_fold'][arm];bm=metric(baseline.sum(0))
                split_rows.append(dict(arm=arm,training_seed=seed,fold_seed=fs,held_out=m,baseline_f1=bm['f1'],difference=m['f1']-bm['f1'],paired_baseline_difference_95=paired(baseline,c),
                    maximum_calibration_minus_held=max(f['selections'][arm]['fitting']['f1']-f['selections'][arm]['held_out']['f1'] for f in report['folds']),
                    normal_false_images=int((c[:200,1]>0).sum()),baseline_normal_false_images=int((baseline[:200,1]>0).sum()),
                    selections=[{k:f['selections'][arm][k] for k in ['arm','epoch','candidate']} for f in report['folds']]))
            split_rows[-1]['rgb_difference']=split_rows[-1]['held_out']['f1']-split_rows[-2]['held_out']['f1']
            split_rows[-1]['paired_rgb_difference_95']=paired(pooled['rgb'],pooled['gray']);summary.extend(split_rows)
        assert [x for x in summary if x['training_seed']==seed]==new.summarize(seed)
    assert gate['rows']==[x for x in summary if x['training_seed']==42]
    first=[x for x in summary if x['training_seed']==42 and x['arm']=='gray']
    def passes(rows):return all(x['difference']>.003 and x['paired_baseline_difference_95'][0]>0 and x['maximum_calibration_minus_held']<.10 and x['normal_false_images']<=x['baseline_normal_false_images'] for x in rows)
    assert gate['repeat_seed123']==passes(first)
    primary=[x for x in summary if x['arm']=='gray'];adopt=len(seeds)==2 and passes(primary)
    result=dict(passed=True,adopt_candidate=adopt,primary_arm='gray',experiments=summary,new_checkpoints_restored=restored,reused_previously_restored_rgb_checkpoints=10,
        candidate_tables_verified=tables_verified,candidate_image_predictions_verified=predictions,unique_validation_images=350,new_checkpoint_sha256=hashes,
        matched_initialization_all_100_common_sampling_and_target_and_reference_rgb_hashes=True,independent_dense_masks_and_inner_outer_choices_verified=True,
        normal_reconstruction=normals,synthetic_diagnosis=synthetic,cross_color_synthetic_diagnosis=cross_color,
        cross_color_diagnostic_limit='Fixed epoch100 and threshold0.5; synthetic labels, not homework F1; no selection from this diagnostic.',
        repeat_gate=gate,neural_initializations=seeds,preflight=v2.read(ROOT/'qa/round19_preflight.json'),source_sha256=protocol['source_sha256'],
        input_protocol_sha256=new.base.sha(new.OUT/'input_protocol.json'),frozen_round18_and_ae_and_unet_unchanged=True,
        official_test_loaded=False,official_test_evaluation_rounds=4,limitations=protocol['limitations'])
    hw2.write_json(new.OUT/'verification.json',result)
    print(json.dumps(dict(passed=True,adopt_candidate=adopt,primary=[x['held_out']['f1'] for x in primary])),flush=True)


if __name__=='__main__':main()

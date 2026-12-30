"""Restore checkpoints and independently audit masks, choices and paired effects."""
from pathlib import Path
import sys,hashlib,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import draem_v20 as new
import numpy as np,torch
import hw2,optimize_hw2 as v2
from scripts.check_round18 import direct_counts,metric
from scripts.check_round17 import independent_mask
from scripts.check_round7 import paired
from sklearn.model_selection import StratifiedKFold,train_test_split


@torch.inference_mode()
def independent_tiles(r,s,records):
    """Separate accumulator formula, same fixed GPU grouping for exact reproducibility."""
    r.eval();s.eval();result=[]
    lin=np.arange(256,dtype=np.float32);edge=np.minimum(lin+.5,255.5-lin)/128.;weight=np.outer(edge,edge)
    for rec in records:
        full=new.parent.cv2.imread(str(ROOT/rec['image'])).astype(np.float32)/255.
        pos=[(y,x) for y in range(0,257,128) for x in range(0,257,128)]
        numerator=np.zeros((512,512),np.float32);denominator=np.zeros_like(numerator)
        for start in [0,8]:
            locations=pos[start:start+8];tiles=np.array([np.moveaxis(full[y:y+256,x:x+256],-1,0) for y,x in locations])
            x=torch.from_numpy(tiles).cuda();out=r(x);p=s(torch.cat((out,x),dim=1)).softmax(1)[:,1].cpu().numpy()
            for (y,x),z in zip(locations,p):
                numerator[y:y+256,x:x+256]+=z*weight;denominator[y:y+256,x:x+256]+=weight
        result.append(numerator/denominator)
    return np.stack(result)


def main():
    new.base.install_test_guard();torch.set_num_threads(4);new.parent.cv2.setNumThreads(1);p=new.prepare()
    gate=v2.read(new.OUT/'repeat_gate.json');seeds=[42]+([123] if gate['repeat_seed123'] else [])
    splits=v2.read(hw2.RESULTS/'splits.json');records=splits['validation_normal']+splits['validation_defective'];truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r')
    assert set(p['training_images']).isdisjoint(p['validation_images'])
    for k in ['original_ae_sha256','prior_unet_sha256']:
        for n,d in p[k].items():assert new.base.sha(hw2.RESULTS/n)==d
    for n,d in p['source_cache_sha256'].items():assert new.base.sha(v2.CACHE/n)==d
    for n,d in p['official_source_manifest']['sha256'].items():assert new.base.sha(ROOT/'reference/draem_official'/n)==d
    restored=0;candidate_images=0;tables_verified=0;checkpoint_hashes={};normal=[];synthetic=[];rows=[];effects=[]
    labels=np.r_[np.zeros(200,int),np.ones(150,int)]
    for seed in seeds:
        initial=[];sampling=[];targets=[];tables=[]
        for arm in new.ARMS:
            dest=new.directory(arm,seed);h=v2.read(dest/'history.json');assert h['epochs']==100 and h['gradient_steps']==3200
            initial.append(h['initial_parameters_sha256']);sampling.append([x['common_sampling_sha256'] for x in h['history']]);targets.append([x['target_sha256'] for x in h['history']])
            for epoch in new.EPOCHS:
                saved=dict(v2.read(dest/f'epoch{epoch}_table.json'),arm=arm);tables.append(saved)
                if arm=='resize_dtd' and seed==42:
                    # Already independently restored in round18, frozen immutable digest checked by prepare().
                    continue
                checkpoint=dest/f'epoch{epoch}.pt';ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
                assert ck['arm']==arm and ck['seed']==seed and ck['epoch']==epoch and ck['config']==new.CONFIG
                assert ck['source_sha256']==new.base.sha(ROOT/'draem_v20.py') and ck['input_protocol_sha256']==new.base.sha(new.OUT/'input_protocol.json')
                assert ck['training_images']==p['training_images']
                r,s=new.base.models(seed);assert new.base.parameter_digest(r,s)==h['initial_parameters_sha256']
                r.load_state_dict(ck['reconstruction']);s.load_state_dict(ck['segmentation']);del ck
                prob,mse=new.probabilities(r,s,records,arm);cache=np.load(dest/f'epoch{epoch}_prob.npy',mmap_mode='r')
                assert np.array_equal(prob,cache) and hashlib.sha256(prob.tobytes()).hexdigest()==saved['probability_sha256'];del cache
                assert np.array_equal(mse[:200],saved['normal_validation_mse'])
                if arm.startswith('patch'):assert np.array_equal(prob[:3],independent_tiles(r,s,records[:3]))
                assert [x['candidate'] for x in saved['candidates']]==new.base.candidate_list('draem_inner_selected')
                for row in saved['candidates']:
                    c=np.array([direct_counts(independent_mask(z,row['candidate']),truth[i]) for i,z in enumerate(prob)])
                    assert np.array_equal(c,row['counts']),(arm,epoch,row['candidate']);candidate_images+=350;tables_verified+=1
                digest=new.base.sha(checkpoint);assert digest==saved['checkpoint_sha256'];checkpoint_hashes[checkpoint.relative_to(new.OUT).as_posix()]=digest;restored+=1
                if epoch==100:
                    assert new.base.parameter_digest(r,s)==h['final_parameters_sha256']
                    n=v2.read(dest/'normal_reconstruction.json');fit=new.normal_mse(r,splits['train_normal'],arm);held=new.normal_mse(r,splits['validation_normal'],arm)
                    assert np.array_equal(fit,n['train_mse']) and np.array_equal(held,n['held_mse']);normal.append(dict(arm=arm,seed=seed,**n))
                    syn=v2.read(dest/'synthetic_diagnosis.json');assert syn==new.synthetic_diagnosis(r,s,seed,arm,splits);synthetic.append(dict(arm=arm,seed=seed,**syn))
                del r,s,prob;torch.cuda.empty_cache();print(dict(restored=restored,arm=arm,epoch=epoch,candidate_predictions=candidate_images),flush=True)
        assert len(set(initial))==1 and all(x==sampling[0] for x in sampling) and all(x==targets[0] for x in targets)
        for fs in new.base.FOLD_SEEDS:
            report=v2.read(new.OUT/f'validation_seed{seed}_{fs}.json');pooled={n:np.zeros((350,4),np.int64) for n in new.ARMS+['inner_selected']}
            folds=list(StratifiedKFold(5,shuffle=True,random_state=fs).split(np.arange(350),labels))
            for f,(fit,held) in zip(report['folds'],folds):
                a,b=train_test_split(fit,test_size=.25,random_state=fs+f['fold'],stratify=labels[fit])
                assert fit.tolist()==f['fitting_indices'] and held.tolist()==f['held_out_indices'] and a.tolist()==f['inner_fitting_indices'] and b.tolist()==f['inner_validation_indices']
                for name in pooled:
                    choices=[]
                    for t in tables:
                        if name=='inner_selected' and t['arm']=='resize_dtd':continue
                        if name!='inner_selected' and t['arm']!=name:continue
                        for row in t['candidates']:choices.append(dict(arm=t['arm'],epoch=t['epoch'],candidate=row['candidate'],f1=metric(np.array(row['counts'])[b].sum(0))['f1']))
                    selected=f['selections'][name];assert choices==selected['inner_candidate_scores'];best=max(choices,key=lambda x:x['f1'])
                    assert all(selected[k]==v for k,v in best.items())
                    t=next(t for t in tables if t['arm']==best['arm'] and t['epoch']==best['epoch']);c=np.array(next(row for row in t['candidates'] if row['candidate']==best['candidate'])['counts'])
                    for ix,key in [(b,'inner_counts'),(fit,'fitting_counts'),(held,'held_out_counts')]:assert np.array_equal(c[ix],selected[key])
                    assert metric(c[fit].sum(0))==selected['fitting'] and metric(c[held].sum(0))==selected['held_out'];pooled[name][held]=c[held]
            for name,c in pooled.items():assert metric(c.sum(0))==report['out_of_fold'][name]
            for before,after in [('resize_dtd','patch_dtd'),('resize_dtd','resize_class8'),('patch_dtd','patch_class8'),('resize_class8','patch_class8')]:
                if before in pooled and after in pooled:
                    effects.append(dict(seed=seed,fold_seed=fs,before=before,after=after,difference=metric(pooled[after].sum(0))['f1']-metric(pooled[before].sum(0))['f1'],paired_95=paired(pooled[before],pooled[after])))
        rows.extend(new.summarize(seed))
    repeat,newrows=new.gate(42);assert gate['repeat_seed123']==repeat and gate['rows']==newrows
    adopt=repeat and new.gate(123)[0]
    result=dict(passed=True,adopt_candidate=adopt,experiments=rows,paired_intervention_effects=effects,new_checkpoints_restored=restored,
        reused_independently_restored_reference_checkpoints=10,candidate_tables_verified=tables_verified,candidate_image_predictions_verified=candidate_images,
        checkpoint_sha256=checkpoint_hashes,normal_reconstruction=normal,synthetic_diagnosis=synthetic,repeat_gate=gate,source_sha256=p['source_sha256'],
        input_protocol_sha256=new.base.sha(new.OUT/'input_protocol.json'),official_test_loaded=False,limitations=p['limitations'])
    hw2.write_json(new.OUT/'verification.json',result);print(json.dumps(dict(passed=True,adopt_candidate=adopt,experiments=rows)),flush=True)


if __name__=='__main__':main()

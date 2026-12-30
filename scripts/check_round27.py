"""Audit pretrained normal-bank identity, distance formula and nested dense masks."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import patch_memory_v27 as new
from scripts import check_round25 as independent

def independent_rows(inner):
    rows=[]
    for seed in new.SEEDS:
        gap=new.v2.read(new.OUT/f'score_{seed}.json')['normal_distance_gap_ratio']
        for fs in new.FOLDS:
            report=new.v2.read(new.OUT/f'validation_{seed}_{fs}_{inner}.json');original=np.zeros((350,4),np.int64)
            for f in report['folds']:original[f['held_out_indices']]=f['original_counts']
            of=independent.metric(original.sum(0))['f1']
            for arm in ['primary',0,1,2]:
                c=np.zeros_like(original);gaps=[];selected=[]
                for f in report['folds']:
                    j=f['selected_index'] if arm=='primary' else arm;v=f['candidates'][j];c[f['held_out_indices']]=v['held_out_counts'];selected.append(j)
                    gaps.append(independent.metric(np.asarray(v['fitting_counts']).sum(0))['f1']-independent.metric(np.asarray(v['held_out_counts']).sum(0))['f1'])
                metric=independent.metric(c.sum(0))
                rows.append(dict(arm=str(arm),bank_seed=seed,fold_seed=fs,inner_seed=inner,held_out=metric,original_f1=of,difference_original=metric['f1']-of,
                    paired_original_95=independent.bootstrap(original,c),maximum_fit_minus_held=max(gaps),selected_indices=selected,normal_false_images=int(np.sum(c[:200,1]>0)),
                    original_normal_false_images=int(np.sum(original[:200,1]>0)),normal_distance_gap_ratio=gap))
    return rows

def independent_gate(rows):
    chosen=[r for r in rows if r['arm']=='primary'];assert len(chosen)==4
    return all(r['difference_original']>.003 and r['paired_original_95'][0]>0 and r['maximum_fit_minus_held']<.10 and abs(r['normal_distance_gap_ratio'])<.10 and r['normal_false_images']<=r['original_normal_false_images'] for r in chosen)

def direct_nearest(query,bank,owner,excluded=None):
    result=[]
    for q in np.asarray(query,np.float64):
        distance=np.mean((bank.astype(np.float64)-q)**2,axis=1)
        if excluded is not None:distance[owner==excluded]=np.inf
        result.append(np.sqrt(distance.min()))
    return np.asarray(result)

@torch.inference_mode()
def main():
    new.guard();p=new.prepare();digest=new.sha(new.OUT/'input_protocol.json');pre=new.v2.read(new.OUT/'preflight.json');assert pre['passed'] and pre['input_protocol_sha256']==digest
    new.hw2.seed_everything(42);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=new.load_encoder(device);initial=new.base.controls.weights_sha(model.state_dict())
    assert not model.training and all(not x.requires_grad and x.grad is None for x in model.parameters())
    memory=new.v2.read(new.OUT/'memory.json');scores=new.v2.read(new.OUT/'scores.json')
    assert memory['frozen_encoder_state_sha256']==scores['frozen_encoder_state_sha256']==initial
    for n,h in {**memory['sha256'],**scores['sha256']}.items():assert new.sha(new.CACHE/n)==h,n
    splits=new.v2.read(new.hw2.RESULTS/'splits.json');records=splits['train_normal'];images=np.load(new.v2.CACHE/'images.npy',mmap_mode='r');truth=np.load(new.v2.CACHE/'truth.npy',mmap_mode='r')
    assert p['training_images']==[r['image'] for r in records] and p['validation_images']==[r['image'] for r in splits['validation_normal']+splits['validation_defective']]
    assert all(not r['defective'] and not r['mask'] for r in records) and set(p['training_images']).isdisjoint(p['validation_images'])
    sample=np.load(new.CACHE/'normal_samples.npy',mmap_mode='r');flat=sample.astype(np.float64).reshape(-1,192);mean=flat.mean(0);std=flat.std(0).clip(.001);del flat
    stat=new.v2.read(new.CACHE/'normalizer.json');assert np.array_equal(mean,stat['mean']) and np.array_equal(std,stat['std'])
    replay_error=0.
    for i in [0,399,799]:
        xx,_=new.hw2.load_arrays(records[i:i+1],512,masks=False);x=torch.from_numpy(xx).to(device)
        z=(x.repeat(1,3,1,1)-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        a=model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(z)))));b=model.layer2(a)
        f=torch.cat([torch.nn.functional.avg_pool2d(a,3,1,1),torch.nn.functional.interpolate(torch.nn.functional.avg_pool2d(b,3,1,1),size=(128,128),mode='bilinear',align_corners=False)],1)[0].cpu().numpy()
        yy,xx=np.mgrid[2:126,2:126];ix=np.random.default_rng(2700+i).choice((yy*128+xx).ravel(),64,replace=False)
        replay_error=max(replay_error,float(np.max(np.abs(f.reshape(192,-1)[:,ix].T-sample[i]))))
    assert replay_error<2e-4
    normal=np.load(new.base.NORMAL_SOURCE/'normal_images.npy',mmap_mode='r');raw,_=new.hw2.load_arrays(records[:128],512,masks=False);assert np.array_equal(raw[:,0],normal);del raw
    normalized=((sample-mean.astype(np.float32))/std.astype(np.float32)).astype(np.float32)
    pixel_residual=np.load(new.base.NORMAL_SOURCE/'normal_residuals.npy',mmap_mode='r');pixel=np.concatenate([new.base.base_score([r[i] for r in pixel_residual])[8:-8:4,8:-8:4].ravel() for i in range(128)])
    nearest_error=fresh_error=0.;bank_audits=[]
    for seed in new.SEEDS:
        data=np.load(new.CACHE/f'bank{seed}.npz');rng=np.random.default_rng(seed);choices=np.stack([rng.choice(64,8,replace=False) for _ in range(800)])
        bank=data['bank'];owner=data['owner'];assert np.array_equal(choices,data['choices']) and np.array_equal(owner,np.repeat(np.arange(800),8))
        assert np.array_equal(bank,normalized[np.arange(800)[:,None],choices].reshape(6400,192))
        tb=torch.from_numpy(bank).to(device);to=torch.from_numpy(owner).to(device)
        record=new.v2.read(new.OUT/f'score_{seed}.json');assert record['bank_sha256']==new.sha(new.CACHE/f'bank{seed}.npz') and not record['official_test_loaded']
        fit=np.load(new.CACHE/f'normal_loo_{seed}.npy',mmap_mode='r');val=np.load(new.CACHE/f'validation_{seed}.npy',mmap_mode='r')
        for array,index,exclude in [(normal,0,0),(normal,127,127),(images,0,None),(images,199,None),(images,200,None),(images,349,None)]:
            x=torch.from_numpy(np.array(array[index:index+1,None])).to(device);z=new.features(model,x).permute(0,2,3,1)
            z=(z-z.new_tensor(stat['mean']))/z.new_tensor(stat['std']);query=z[0].reshape(-1,192)
            selected=np.random.default_rng(27000+index).choice(len(query),12,replace=False)
            reference=direct_nearest(query[selected].cpu().numpy(),bank,owner,exclude)
            measured=new.nearest(query[selected],tb,to,exclude).cpu().numpy();nearest_error=max(nearest_error,float(np.max(np.abs(reference-measured))))
            fresh=new.raw_map(z[0],tb,to,exclude).cpu().numpy();saved=(fit if exclude is not None else val)[index]
            fresh_error=max(fresh_error,float(np.max(np.abs(fresh-saved))))
        q=np.asarray(fit[:,8:-8:4,8:-8:4]).ravel();offset=float(np.quantile(q,.99));q999=float(np.quantile(q,.999));scale=float(np.quantile(pixel,.999)/(q999-offset))
        fit_mean=float(q.mean(dtype=np.float64));held_mean=float(val[:200,8:-8:4,8:-8:4].mean(dtype=np.float64));gap=held_mean/fit_mean-1
        assert offset==record['tail_offset_q99'] and q999==record['raw_q999'] and scale==record['normalizer']
        assert fit_mean==record['fit_loo_mean'] and held_mean==record['held_normal_mean'] and gap==record['normal_distance_gap_ratio']
        self_dist=[];loo_dist=[]
        for i in range(128):
            query=torch.from_numpy(normalized[i]).to(device);self_dist.extend(new.nearest(query,tb,to).cpu().tolist());loo_dist.extend(new.nearest(query,tb,to,i).cpu().tolist())
        assert float(np.mean(self_dist))==record['sampled_self_mean'] and float(np.mean(loo_dist))==record['sampled_loo_mean']
        assert record['sampled_self_mean']<=record['sampled_loo_mean']
        bank_audits.append(dict(bank_seed=seed,bank_size=len(bank),owners=800,normal_distance_gap_ratio=gap))
    assert nearest_error<2e-4 and fresh_error<2e-4
    assert initial==new.base.controls.weights_sha(model.state_dict()) and all(x.grad is None for x in model.parameters());del model;torch.cuda.empty_cache()
    original=new.v2.read(new.ORIGINAL/'validation_components.json');labels=np.array([e['defective'] for e in original]);assert labels.tolist()==[False]*200+[True]*150
    pix=np.load(new.v2.CACHE/'ensemble.npy',mmap_mode='r');aa,bb=[np.load(new.v2.CACHE/f'denoise_seed{s}.npy',mmap_mode='r') for s in new.SEEDS]
    entries={};component_count=0
    for seed in new.SEEDS:
        entries[seed]=[new.v2.read(new.OUT/f'components_{seed}_{j}.json') for j in range(3)];assert entries[seed][0]==original
        record=new.v2.read(new.OUT/f'score_{seed}.json');maps=np.load(new.CACHE/f'validation_{seed}.npy',mmap_mode='r')
        for j,arm in enumerate(new.ARMS):
            for i,entry in enumerate(entries[seed][j]):
                score=(1-arm['weight'])*new.v2.score_map(pix[i],'squared',3,8)+arm['weight']*record['normalizer']*np.maximum(maps[i]-record['tail_offset_q99'],0)
                score[:8]=score[-8:]=0;score[:,:8]=score[:,-8:]=0
                assert new.components(score,(aa[i]+bb[i])/2)==entry['components']
                assert entry['image']==original[i]['image'] and entry.get('label_geometry')==original[i].get('label_geometry');component_count+=1
    summary=new.v2.read(new.OUT/'summary.json');assert summary['rows']==independent_rows(new.INNER) and summary['first_gate_passed']==independent_gate(summary['rows'])
    held_count=inner_count=fit_count=original_count=0;inners=[new.INNER]+([new.INNER_REPLICATION] if summary['first_gate_passed'] else []);cfg=p['geometry_config']
    for inner in inners:
        for seed in new.SEEDS:
            for fs in new.FOLDS:
                report=new.v2.read(new.OUT/f'validation_{seed}_{fs}_{inner}.json');assert report['input_protocol_sha256']==digest and not report['official_test_loaded']
                old=new.v2.read(new.ORIGINAL/f'validation_{fs}.json');seen=[]
                for fold,(fit,held),origin in zip(report['folds'],StratifiedKFold(5,shuffle=True,random_state=fs).split(original,labels),old['folds']):
                    a,b=train_test_split(fit,test_size=.25,stratify=labels[fit],random_state=inner+fold['fold'])
                    assert fold['fitting_indices']==fit.tolist() and fold['held_out_indices']==held.tolist() and fold['inner_fitting_indices']==a.tolist() and fold['inner_validation_indices']==b.tolist()
                    assert set(a).isdisjoint(b) and set(fit).isdisjoint(held);seen.extend(held.tolist())
                    assert fold['selected_index']==max(fold['inner_history'],key=lambda q:q['inner_f1'])['candidate_index']
                    for j in range(3):
                        e=entries[seed][j];ii=fold['inner_history'][j];oo=fold['candidates'][j]
                        assert new.export_models(new.fit_models(e,a,cfg))==ii['models'] and new.export_models(new.fit_models(e,fit,cfg))==oo['models']
                        inner_count+=independent.verify_predictions(e,truth,b,ii['models'],cfg,ii['inner_counts'])
                        held_count+=independent.verify_predictions(e,truth,held,oo['models'],cfg,oo['held_out_counts'])
                        fit_count+=independent.verify_predictions(e,truth,fit,oo['models'],cfg,oo['fitting_counts'])
                        assert independent.metric(np.asarray(ii['inner_counts']).sum(0))['f1']==ii['inner_f1']
                        assert independent.metric(np.asarray(oo['held_out_counts']).sum(0))==oo['held_out'] and independent.metric(np.asarray(oo['fitting_counts']).sum(0))==oo['fitting']
                    assert fold['original_counts']==origin['held_out_counts']==fold['candidates'][0]['held_out_counts'];original_count+=len(held)
                    print(dict(bank_seed=seed,partition=fs,fold=fold['fold'],independent_held_masks=held_count),flush=True)
                assert sorted(seen)==list(range(350))
    adopted=summary['first_gate_passed']
    if adopted:
        extra=new.v2.read(new.OUT/'replication_summary.json');assert extra['rows']==independent_rows(new.INNER_REPLICATION) and extra['gate_passed']==independent_gate(extra['rows']);adopted=extra['gate_passed']
    assert new.prepare()==p
    result=dict(passed=True,adopt_candidate=adopted,official_test_loaded=False,official_test_evaluation_rounds=5,neural_training=False,input_protocol_sha256=digest,source_sha256=p['source_sha256'],
        rows=summary['rows'],banks_audited=bank_audits,feature_sample_replay_max_error=replay_error,independent_direct_distance_max_error=nearest_error,fresh_score_max_error=fresh_error,
        frozen_encoder_verified=True,normalizer_and_bank_identity_verified=True,own_image_exclusion_verified=True,normal_calibration_recomputed=True,
        components_recomputed=component_count,independent_held_masks_verified=held_count,independent_inner_masks_verified=inner_count,independent_fit_masks_verified=fit_count,original_masks_verified=original_count,
        original_control_exact=True,independent_summary_bootstrap_verified=True,inference_label_independence_verified=True,limitations=p['limitations'])
    new.hw2.write_json(new.OUT/'verification.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['rows','limitations','source_sha256']}),flush=True)

if __name__=='__main__':
    with threadpool_limits(2):main()

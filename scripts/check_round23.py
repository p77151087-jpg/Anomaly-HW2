"""Replay nested selection, dense masks, score maps and fixed-AE provenance."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.model_selection import StratifiedKFold,train_test_split
from threadpoolctl import threadpool_limits
import cwssim_v23 as new
import bottleneck_hw2 as diag

def direct(mask,truth):
    tp=int(np.count_nonzero(mask&truth));fp=int(np.count_nonzero(mask&~truth));fn=int(np.count_nonzero(~mask&truth));tn=int(np.count_nonzero(~mask&~truth))
    return [tp,fp,fn,tn]

def dense(shapes):
    yy,xx=np.mgrid[:512,:512];coords=np.stack([yy,xx],-1);mask=np.zeros((512,512),bool)
    for s in shapes:
        q=(coords-np.asarray(s['center']))@np.asarray(s['vectors'])
        mask|=np.sum((q/np.asarray(s['axes']))**2,-1)<=1.
    return mask

def main():
    new.guard();p=new.prepare();cache=new.cache_maps();manifest=new.v2.read(new.OUT/'component_manifest.json')
    for n,h in manifest['components_sha256'].items():assert new.sha(new.OUT/n)==h
    entries=[new.v2.read(new.OUT/f'components_{j}.json') for j in range(5)]
    assert entries[0]==new.v2.read(new.BASE_COMPONENTS)
    truth=np.load(new.v2.CACHE/'truth.npy',mmap_mode='r');labels=np.array([e['defective'] for e in entries[0]])
    assert len(labels)==350 and labels[:200].sum()==0 and labels[200:].sum()==150
    x=np.load(new.v2.CACHE/'images.npy',mmap_mode='r');cw=np.load(new.CACHE/'validation_cw.npy',mmap_mode='r')
    rs=[np.load(new.v2.CACHE/n,mmap_mode='r') for n in ['signed.npy','denoise_seed42.npy','denoise_seed123.npy']]
    score_checks=0
    for i in [0,199,200,250,349]:
        recomputed=new.cw_map(x[i],[r[i] for r in rs]);assert np.array_equal(recomputed,cw[i]);score_checks+=1
        for j,w in enumerate(new.WEIGHTS):
            score=new.fused_score([r[i] for r in rs],cw[i],cache['normalizer'],w)
            found=new.enrich(score,(rs[1][i]+rs[2][i])/2.)
            converted=[{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in c.items()} for c in found]
            assert converted==entries[j][i]['components']
    normal=np.load(new.CACHE/'normal_cw.npy',mmap_mode='r');nr=np.load(new.CACHE/'normal_residuals.npy',mmap_mode='r')
    qb=float(np.quantile(np.concatenate([new.base_score([r[i] for r in nr])[8:-8:4,8:-8:4].ravel() for i in range(128)]),.999))
    qc=float(np.quantile(np.asarray(normal[:,8:-8:4,8:-8:4]).ravel(),.999))
    assert qb==cache['normal_baseline_q999'] and qc==cache['normal_cw_q999'] and qb/qc==cache['normalizer']
    for n,h in p['normal_image_sha256'].items():assert new.sha(new.ROOT/n)==h
    inner_verified=held_verified=fit_verified=0;config=p['geometry_config'];seeds=[2320]
    g=new.v2.read(new.OUT/'repeat_gate.json')
    if g['repeat_inner_split']:seeds.append(23320)
    summaries=[]
    for inner_seed in seeds:
        for fs in new.FOLD_SEEDS:
            report=new.v2.read(new.OUT/f'validation_{fs}_{inner_seed}.json')
            reference=new.v2.read(new.hw2.RESULTS/f'optimization_v13/baseline/validation_{fs}.json')
            seen=[]
            expected=list(StratifiedKFold(5,shuffle=True,random_state=fs).split(entries[0],labels))
            for f,old,(fit,held) in zip(report['folds'],reference['folds'],expected):
                a,b=train_test_split(fit,test_size=.25,stratify=labels[fit],random_state=inner_seed+f['fold'])
                assert f['fitting_indices']==fit.tolist() and f['held_out_indices']==held.tolist()
                assert f['inner_fitting_indices']==a.tolist() and f['inner_validation_indices']==b.tolist()
                assert set(a).isdisjoint(b) and set(a)|set(b)==set(fit) and set(fit).isdisjoint(held)
                assert len(a)==210 and len(b)==len(held)==70;seen.extend(held)
                for j,row in enumerate(f['inner_history']):
                    model=new.fit_models(entries[j],a,config);c=new.counts(entries[j],truth,b,model,config)
                    assert np.array_equal(c,row['inner_counts']) and row['inner_f1']==new.hw2.confusion_metrics(*c.sum(0))['f1']
                    assert row['models']==new.export_models(model)
                    if isinstance(model[1],new.ConstantFilter):
                        y=[int(k==entries[j][i].get('diagnostic_nearest_component') and np.linalg.norm(np.asarray(c['center'])-entries[j][i]['label_geometry']['center'])<=10)
                           for i in a for k,c in enumerate(entries[j][i]['components']) if new.multi.eligible(c)]
                        assert set(y)=={model[1].value}
                    inner_verified+=len(b)
                assert f['selected_index']==max(f['inner_history'],key=lambda r:r['inner_f1'])['candidate_index']
                for j,row in enumerate(f['candidates']):
                    model=new.restore_models(row['models']);retrained=new.fit_models(entries[j],fit,config)
                    assert row['models']==new.export_models(retrained)
                    hc=[]
                    for i in held:
                        e={'components':entries[j][i]['components']};prediction=dense(diag.shapes(e,model,config))
                        assert np.array_equal(prediction,new.multi.predict(e,model,config))
                        poisoned=dict(e,label_geometry={'axes':[999.,999.],'center':[-999.,-999.]},defective=not labels[i],diagnostic_nearest_component=-1)
                        assert np.array_equal(new.multi.predict(poisoned,model,config),prediction)
                        hc.append(direct(prediction,truth[i]))
                    assert np.array_equal(hc,row['held_out_counts'])
                    assert new.hw2.confusion_metrics(*np.sum(hc,0))==row['held_out']
                    fc=new.counts(entries[j],truth,fit,model,config);assert np.array_equal(fc,row['fitting_counts'])
                    held_verified+=len(held);fit_verified+=len(fit)
                    if j==0:assert np.array_equal(hc,old['held_out_counts'])
                print(dict(audit_fold_seed=fs,inner_seed=inner_seed,fold=f['fold'],held_verified=held_verified),flush=True)
            assert sorted(seen)==list(range(350))
        summaries.extend(new.summarize(inner_seed))
    first,rows=new.gate(2320);assert first==g['repeat_inner_split'] and rows==g['rows']
    result=dict(passed=True,adopt_candidate=first and new.gate(23320)[0],experiments=summaries,
        primary=[r for r in summaries if r['arm']=='primary'],held_image_predictions_verified=held_verified,
        inner_candidate_image_predictions_verified=inner_verified,fitting_image_predictions_verified=fit_verified,
        independent_dense_masks=True,normalizer_recomputed_from_original_AE_fit_normals_only=True,
        label_independence_verified=True,selection_refit_verified=True,baseline_exactly_preserved=True,
        score_images_exactly_recomputed=score_checks,checkpoint_sha256=p['checkpoint_sha256'],source_sha256=p['source_sha256'],
        input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),official_test_loaded=False,limitations=p['limitations'])
    new.hw2.write_json(new.OUT/'verification.json',result)
    print(json.dumps(dict(passed=True,adopt=result['adopt_candidate'],primary=result['primary'])),flush=True)

if __name__=='__main__':
    with threadpool_limits(2):main()

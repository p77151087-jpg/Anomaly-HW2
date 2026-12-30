"""Audit one frozen Test comparison without changing any selection."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from threadpoolctl import threadpool_limits
import cwssim_test as test
import bottleneck_hw2 as diag

def dense(shapes):
    yy,xx=np.mgrid[:512,:512];coords=np.stack([yy,xx],-1);mask=np.zeros((512,512),bool)
    for s in shapes:mask|=np.sum((((coords-np.asarray(s['center']))@np.asarray(s['vectors']))/np.asarray(s['axes']))**2,-1)<=1.
    return mask

def direct(mask,truth):return [int(np.count_nonzero(mask&truth)),int(np.count_nonzero(mask&~truth)),int(np.count_nonzero(~mask&truth)),int(np.count_nonzero(~mask&~truth))]

def main():
    cw=test.cw;p=test.check_frozen();r=cw.v2.read(test.OUT/'test.json');rows=cw.v2.read(test.OUT/'test_per_image.json')
    assert r['freeze_sha256']==cw.sha(test.OUT/'frozen_selection.json') and r['frozen_at']==p['frozen_at'] and r['images']==len(rows)==1150
    chosen,history,evidence=test.selection();assert chosen['index']==p['chosen_index'] and chosen['weight']==p['weight'] and history==p['selection_rows'] and evidence==p['selection_evidence_sha256']
    entries=cw.v2.read(cw.OUT/f"components_{p['chosen_index']}.json");fit=cw.fit_models(entries,np.arange(350),p['geometry_config']);assert cw.export_models(fit)==p['cw_models']
    for n,h in r['cache_sha256'].items():assert cw.sha(test.CACHE/n)==h,n
    residuals=np.load(test.CACHE/'residuals.npy',mmap_mode='r');scores=np.load(test.CACHE/'cw_scores.npy',mmap_mode='r');packed=np.load(test.CACHE/'predictions_packed.npy',mmap_mode='r')
    models=[cw.v4.restore(p['baseline_models']),cw.restore_models(p['cw_models'])];weights=[0.,p['weight']];counts=[]
    for i,(record,row) in enumerate(zip(p['test_manifest'],rows)):
        assert record['image']==row['image'] and row['image_sha256']==cw.sha(test.ROOT/record['image'])
        assert row['mask_sha256']==(cw.sha(test.ROOT/record['mask']) if record['mask'] else None)
        truth=test.load_truth(record);rs=[residuals[k,i] for k in range(3)];measured=[]
        for j,(model,w) in enumerate(zip(models,weights)):
            score=cw.fused_score(rs,scores[i],p['normalizer'],w);components=cw.enrich(score,(rs[1]+rs[2])/2.)
            shapes=diag.shapes({'components':components},model,p['geometry_config']);mask=dense(shapes)
            assert np.array_equal(mask,np.unpackbits(packed[j,i],axis=-1))
            clean={'components':components};poisoned=dict(clean,label_geometry={'axes':[999,999],'center':[-999,-999]},defective=not record['defective'],diagnostic_nearest_component=-1)
            if i%100==0:assert np.array_equal(cw.multi.predict(clean,model,p['geometry_config']),cw.multi.predict(poisoned,model,p['geometry_config']))
            measured.append(direct(mask,truth));assert bool(mask.any())==(row['image_categories'][j] in [0,1])
        assert measured==row['counts'];counts.append(measured)
        if i%100==0:print(dict(test_masks_audited=2*(i+1)),flush=True)
    counts=np.asarray(counts)
    for j,arm in enumerate(r['arms']):assert cw.hw2.confusion_metrics(*counts[:,j].sum(0))==arm['pixel_metrics']
    old=cw.v2.read(cw.v4.OUT/'test_per_image.json');exact=np.array_equal(counts[:,0],np.array([x['counts'] for x in old]));assert exact and r['baseline_exactly_matches_historical_per_image_counts']
    assert r['paired_difference_95']==test.paired(counts[:,0],counts[:,1])
    for i in [0,499,999,1000,1149]:
        x,_=cw.hw2.load_arrays([p['test_manifest'][i]],512,masks=False);assert np.array_equal(cw.cw_map(x[0,0],[residuals[k,i] for k in range(3)]),scores[i])
    v=dict(passed=True,official_test_loaded=True,official_test_evaluation_rounds=5,adopt_candidate=False,freeze_sha256=r['freeze_sha256'],
        source_sha256=p['source_sha256'],test_sha256=cw.sha(test.OUT/'test.json'),per_image_sha256=cw.sha(test.OUT/'test_per_image.json'),
        independent_dense_masks_verified=2300,score_images_bit_exactly_recomputed=5,train_only_selection_and_refit_verified=True,
        inference_label_independence_verified=True,baseline_exactly_preserved=True,test_used_for_selection=False,limitations=p['limitations'])
    cw.hw2.write_json(test.OUT/'verification.json',v);print(json.dumps(v),flush=True)

if __name__=='__main__':
    with threadpool_limits(2):main()

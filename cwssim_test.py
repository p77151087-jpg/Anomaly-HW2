"""User-requested, frozen CW-SSIM Test benchmark after Round23 validation.

Train-only freeze and Test evaluation run in separate processes. Only one
positive fusion weight is selected, using pooled prior inner-validation counts.
The validation rejection remains in force; this benchmark is exploratory.
"""
from __future__ import annotations
import argparse,json,time,sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from threadpoolctl import threadpool_limits
import cwssim_v23 as cw

ROOT=cw.ROOT
OUT=cw.hw2.RESULTS/'optimization_v23_test'
CACHE=ROOT/'.cache/cwssim_test'
SOURCES=['cwssim_test.py','scripts/check_cwssim_test.py','scripts/run_cwssim_test.py']
WORKERS=3

def now():return datetime.now(timezone.utc).isoformat()

def selection():
    counts=np.zeros((5,4),np.int64);paths=[]
    for fs in cw.FOLD_SEEDS:
        path=cw.OUT/f'validation_{fs}_2320.json';report=cw.v2.read(path);paths.append(path)
        for f in report['folds']:
            for j,r in enumerate(f['inner_history']):
                assert r['candidate_index']==j and r['weight']==cw.WEIGHTS[j]
                counts[j]+=np.asarray(r['inner_counts']).sum(0)
    rows=[dict(index=j,weight=cw.WEIGHTS[j],counts=c.tolist(),pixel_metrics=cw.hw2.confusion_metrics(*c)) for j,c in enumerate(counts)]
    chosen=max(rows[1:],key=lambda r:r['pixel_metrics']['f1'])
    return chosen,rows,{p.relative_to(ROOT).as_posix():cw.sha(p) for p in paths}

def check_frozen():
    p=cw.v2.read(OUT/'frozen_selection.json')
    for n,h in {**p['source_sha256'],**p['dependency_sha256'],**p['selection_evidence_sha256']}.items():assert cw.sha(ROOT/n)==h,n
    for n,h in p['checkpoint_sha256'].items():assert cw.sha(cw.hw2.RESULTS/n)==h,n
    assert cw.CW==p['cw'] and cw.pyrtools.__version__==p['pyrtools_version'] and WORKERS==p['workers']
    return p

def freeze():
    cw.guard();OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'frozen_selection.json').exists():check_frozen();print('Existing Test freeze retained.');return
    old=cw.prepare();verification=cw.v2.read(cw.OUT/'verification.json');assert verification['passed'] and not verification['adopt_candidate']
    chosen,rows,evidence=selection();j=chosen['index'];entries=cw.v2.read(cw.OUT/f'components_{j}.json')
    models=cw.fit_models(entries,np.arange(350),old['geometry_config']);specs=cw.export_models(models);restored=cw.restore_models(specs)
    for e in entries:assert np.array_equal(cw.multi.predict({'components':e['components']},models,old['geometry_config']),cw.multi.predict({'components':e['components']},restored,old['geometry_config']))
    # Threading changes throughput only; check the exact Train score bytes first.
    images=np.load(cw.v2.CACHE/'images.npy',mmap_mode='r');res=[np.load(cw.v2.CACHE/n,mmap_mode='r') for n in ['signed.npy','denoise_seed42.npy','denoise_seed123.npy']]
    scores=np.load(cw.CACHE/'validation_cw.npy',mmap_mode='r');probe=[0,200,349];t=time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        jobs=[pool.submit(cw.cw_map,images[i],[r[i] for r in res]) for i in probe]
        for i,future in zip(probe,jobs):assert np.array_equal(future.result(),scores[i]),i
    base=cw.v2.read(cw.v4.OUT/'frozen_selection.json');splits=cw.v2.read(cw.hw2.RESULTS/'splits.json');test=splits['test']
    assert len(test)==1150 and sum(r['defective'] for r in test)==150
    train_ids={r['image'] for r in splits['train_normal']+splits['validation_normal']+splits['validation_defective']}
    assert train_ids.isdisjoint(r['image'] for r in test)
    p=dict(frozen_at=now(),selection='Best nonzero weight from summed prior inner-validation pixel counts across both five-fold partitions. Original zero-weight arm retained as historical baseline. No Test metrics choose the weight.',
        chosen_index=j,weight=chosen['weight'],selection_rows=rows,selection_evidence_sha256=evidence,
        cw_models=specs,baseline_models=base['models'],geometry_config=old['geometry_config'],cw=cw.CW,
        normalizer=cw.v2.read(cw.OUT/'score_cache.json')['normalizer'],normalizer_source_sha256=cw.sha(cw.OUT/'score_cache.json'),
        checkpoint_sha256=old['checkpoint_sha256'],source_sha256={n:cw.sha(ROOT/n) for n in SOURCES},
        dependency_sha256={n:cw.sha(ROOT/n) for n in ['cwssim_v23.py',*cw.DEPS]},
        components_sha256=cw.sha(cw.OUT/f'components_{j}.json'),baseline_frozen_sha256=cw.sha(cw.v4.OUT/'frozen_selection.json'),
        prior_validation_sha256=cw.sha(cw.OUT/'verification.json'),validation_adoption_gate_passed=False,
        test_manifest=test,test_manifest_sha256=cw.sha(cw.hw2.RESULTS/'splits.json'),pyrtools_version=cw.pyrtools.__version__,
        workers=WORKERS,threaded_train_score_probes=probe,threaded_train_scores_bit_exact=True,probe_seconds=time.time()-t,
        official_test_images_opened_during_freeze=False,neural_training=False,batch_size=4,
        authorization='User explicitly requested Test after the rejected Round23 validation experiment.',
        protocol='Fit final CW geometry on the350 official Train validation images only; retain historical full-Train baseline. Freeze before opening any Test pixels. Evaluate original AE and exactly one CW variant on1150 Test images. Never change models, weight, threshold or normalizer using Test results.',
        limitations='Fifth benchmark of the same previously exposed official Test, not a fresh independent holdout. Validation pool reused adaptively; pooled inner selection overlaps and is not an unbiased generalization estimate. Previous validation gate failed; no automatic model promotion from this Test.')
    cw.hw2.write_json(OUT/'frozen_selection.json',p)
    print(json.dumps(dict(frozen=True,weight=p['weight'],selection=[dict(weight=r['weight'],f1=r['pixel_metrics']['f1']) for r in rows])),flush=True)

def prediction(residuals,cw_score,p,models,weight):
    score=cw.fused_score(residuals,cw_score,p['normalizer'],weight)
    components=cw.enrich(score,(residuals[1]+residuals[2])/2.)
    return cw.multi.predict({'components':components},models,p['geometry_config'])

def load_truth(record):
    if not record['mask']:return np.zeros((512,512),bool)
    with Image.open(ROOT/record['mask']) as mask:return np.asarray(mask.convert('L'))>0

def paired(a,b):
    rng=np.random.default_rng(2301);diff=[]
    for _ in range(2000):
        ix=rng.integers(len(a),size=len(a));diff.append(cw.hw2.confusion_metrics(*b[ix].sum(0))['f1']-cw.hw2.confusion_metrics(*a[ix].sum(0))['f1'])
    return np.quantile(diff,[.025,.975]).tolist()

@torch.inference_mode()
def evaluate():
    p=check_frozen()
    if (OUT/'test.json').exists():print(json.dumps(cw.v2.read(OUT/'test.json')),flush=True);return
    CACHE.mkdir(parents=True,exist_ok=True);records=p['test_manifest'];n=len(records);progress=OUT/'progress.json'
    mode='r+' if progress.exists() else 'w+'
    residuals=np.lib.format.open_memmap(CACHE/'residuals.npy',mode=mode,dtype=np.float32,shape=(3,n,512,512))
    scores=np.lib.format.open_memmap(CACHE/'cw_scores.npy',mode=mode,dtype=np.float32,shape=(n,512,512))
    masks=np.lib.format.open_memmap(CACHE/'predictions_packed.npy',mode=mode,dtype=np.uint8,shape=(2,n,512,64))
    rows=[];offset=0
    if progress.exists():
        r=cw.v2.read(progress);assert r['freeze_sha256']==cw.sha(OUT/'frozen_selection.json');rows=r['per_image'];offset=len(rows);assert offset%4==0 or offset==n
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');cw.hw2.seed_everything();networks=cw.v3.load_models('ensemble',device)
    for model in networks.values():
        assert not model.training
        for parameter in model.parameters():parameter.requires_grad_(False)
    models=[cw.v4.restore(p['baseline_models']),cw.restore_models(p['cw_models'])];weights=[0.,p['weight']]
    old_rows=cw.v2.read(cw.v4.OUT/'test_per_image.json');assert [r['image'] for r in old_rows]==[r['image'] for r in records]
    t=time.time()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for start in range(offset,n,4):
            images,_=cw.hw2.load_arrays(records[start:start+4],512,masks=False);x=torch.from_numpy(images).to(device)
            rs=[(networks[name](x)-x)[:,0].cpu().numpy() for name in cw.NAMES]
            futures=[pool.submit(cw.cw_map,images[k,0],[r[k] for r in rs]) for k in range(len(images))]
            for k,future in enumerate(futures):
                i=start+k;residuals[:,i]=np.stack([r[k] for r in rs]);scores[i]=future.result()
                predicted=[prediction([r[k] for r in rs],scores[i],p,m,w) for m,w in zip(models,weights)]
                # Test masks and class labels enter only after both predictions exist.
                truth=load_truth(records[i]);counts=[];categories=[]
                for arm,mask in enumerate(predicted):
                    masks[arm,i]=np.packbits(mask,axis=-1);counts.append(cw.v2.direct_metrics(mask,truth).tolist())
                    defective=records[i]['defective'];positive=bool(mask.any());categories.append(0 if defective and positive else 1 if positive else 2 if defective else 3)
                rows.append(dict(image=records[i]['image'],defective=records[i]['defective'],counts=counts,image_categories=categories,
                    image_sha256=cw.sha(ROOT/records[i]['image']),mask_sha256=cw.sha(ROOT/records[i]['mask']) if records[i]['mask'] else None))
            residuals.flush();scores.flush();masks.flush()
            cw.hw2.write_json(progress,dict(freeze_sha256=cw.sha(OUT/'frozen_selection.json'),per_image=rows,completed_images=len(rows)))
            if start%40==0:print(dict(test_images=len(rows),total=n,seconds=round(time.time()-t,1),weight=p['weight']),flush=True)
    counts=np.array([r['counts'] for r in rows]);arms=[]
    for j,name in enumerate(['original_ae','ae_plus_cwssim']):
        categories=np.bincount([r['image_categories'][j] for r in rows],minlength=4)
        arms.append(dict(name=name,weight=weights[j],pixel_metrics=cw.hw2.confusion_metrics(*counts[:,j].sum(0)),image_metrics_separate=cw.hw2.confusion_metrics(*categories),
            normal_false_images=int(sum(r['image_categories'][j]==1 for r in rows)),normal_images=1000))
    exact=np.array_equal(counts[:,0],np.array([r['counts'] for r in old_rows]))
    result=dict(evaluated_at=now(),frozen_at=p['frozen_at'],freeze_sha256=cw.sha(OUT/'frozen_selection.json'),images=n,arms=arms,
        difference_pixel_f1=arms[1]['pixel_metrics']['f1']-arms[0]['pixel_metrics']['f1'],paired_difference_95=paired(counts[:,0],counts[:,1]),
        baseline_exactly_matches_historical_per_image_counts=exact,official_test_evaluation_rounds=5,official_test_loaded=True,
        validation_adoption_gate_passed=False,adopt_candidate=False,seconds=time.time()-t,neural_weights_fixed=True,
        cache_sha256={path.name:cw.sha(path) for path in [CACHE/'residuals.npy',CACHE/'cw_scores.npy',CACHE/'predictions_packed.npy']},
        limitations=p['limitations'])
    cw.hw2.write_json(OUT/'test_per_image.json',rows);cw.hw2.write_json(OUT/'test.json',result)
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['freeze','evaluate']);a=parser.parse_args()
    with threadpool_limits(2):
        if a.command=='freeze':freeze()
        else:evaluate()

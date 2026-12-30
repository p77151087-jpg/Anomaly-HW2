"""Validate paired synthesis, enclosing targets, workers and joint gradients before scoring."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import draem_v18 as new
import numpy as np,torch
import hw2,optimize_hw2 as v2
from scripts.check_round17 import independent_mask

def main():
    new.base.install_test_guard();torch.set_num_threads(4)
    splits=v2.read(hw2.RESULTS/'splits.json');train=splits['train_normal'];normal=splits['validation_normal']
    samples={};worker_signatures={};norms={}
    for arm in new.ARMS:
        d=new.MatchedDataset(train,arm,42,length=32);samples[arm]=[d[i] for i in range(32)]
        for x in samples[arm]:
            assert x['image'].shape==x['augmented_image'].shape==(3,256,256)
            assert np.isfinite(x['augmented_image']).all() and np.array_equal(x['image']*(1-x['support']),x['augmented_image']*(1-x['support']))
            assert set(np.unique(x['anomaly_mask']))<=set([0.,1.]) and np.all(x['anomaly_mask'][x['support'].astype(bool)])
            if arm.endswith('exact'):assert np.array_equal(x['support'],x['anomaly_mask'])
        assert any(x['support'].any() for x in samples[arm]) and any(not x['support'].any() for x in samples[arm])
        loader=new.DataLoader(d,batch_size=8,num_workers=4,worker_init_fn=new.base.worker_seed,generator=torch.Generator().manual_seed(1030))
        loaded=[];loaded_common=[];loaded_clean=[];loaded_support=[]
        for batch in loader:
            assert torch.isfinite(batch['augmented_image']).all();loaded.extend(batch['augmented_image'].numpy())
            loaded_common.extend(batch['common_signature'].numpy());loaded_clean.extend(batch['image'].numpy());loaded_support.extend(batch['support'].numpy())
        expected=np.stack([x['augmented_image'] for x in samples[arm]])
        if not np.array_equal(np.stack(loaded),expected):
            print(dict(mismatch_arm=arm,common_equal=np.array_equal(loaded_common,[x['common_signature'] for x in samples[arm]]),
                clean_equal=np.array_equal(loaded_clean,[x['image'] for x in samples[arm]]),support_equal=np.array_equal(loaded_support,[x['support'] for x in samples[arm]]),
                maximum_input_difference=float(np.abs(np.stack(loaded)-expected).max())),flush=True)
        assert np.array_equal(np.stack(loaded),np.stack([x['augmented_image'] for x in samples[arm]]))
        worker_signatures[arm]=hashlib.sha256(np.stack(loaded).tobytes()).hexdigest()
        held=new.MatchedDataset(normal,arm,42,length=32)
        assert all(np.array_equal(d[i]['anomaly_mask'],held[i]['anomaly_mask']) for i in range(32))
        batch=[x for x in samples[arm] if x['support'].any()][:2]
        a=torch.from_numpy(np.stack([x['augmented_image'] for x in batch])).cuda();clean=torch.from_numpy(np.stack([x['image'] for x in batch])).cuda()
        target=torch.from_numpy(np.stack([x['anomaly_mask'] for x in batch])).cuda()
        r,s=new.base.models(42)
        with torch.autocast('cuda',dtype=torch.bfloat16):rec=r(a);z=s(torch.cat([rec,a],1))
        focal=new.base.FocalLoss()(z.float().softmax(1),target)
        gradients=torch.autograd.grad(focal,[rec,r.encoder.block1[0].weight,s.encoder_segment.block1[0].weight],retain_graph=True)
        values=[float(g.float().norm()) for g in gradients];assert all(np.isfinite(v) and v>0 for v in values);norms[arm]=values
        total=focal+(rec.float()-clean).square().mean()+new.base.SSIM()(rec.float(),clean);total.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in [*r.parameters(),*s.parameters()])
        del r,s,rec,z,gradients,total,focal,a,clean,target,batch;torch.cuda.empty_cache()
    for i in range(32):
        common=[samples[n][i]['common_signature'] for n in new.ARMS];assert all(np.array_equal(x,common[0]) for x in common)
        for a,b in [('perlin_exact','perlin_ellipse'),('crack_exact','crack_ellipse')]:
            assert np.array_equal(samples[a][i]['augmented_image'],samples[b][i]['augmented_image'])
    assert any(not np.array_equal(a['anomaly_mask'],b['anomaly_mask']) for a,b in zip(samples['crack_exact'],samples['crack_ellipse']))
    # Independent dense PCA target construction, not the bounded implementation.
    from scipy.ndimage import label
    for arm in ['perlin_exact','crack_exact']:
        for item in samples[arm]:
            mask=item['support'][0].astype(bool);out=np.zeros_like(mask);labels,n=label(mask);Y,X=np.ogrid[:256,:256]
            for k in range(1,n+1):
                yy,xx=np.nonzero(labels==k);x=xx.astype(float);y=yy.astype(float);cx,cy=x.mean(),y.mean()
                d=np.stack([x-cx,y-cy]);eig,vec=np.linalg.eigh(np.cov(d,bias=True));axes=np.maximum(2*np.sqrt(np.maximum(eig[::-1],0)),.75)
                u,v=vec[:,-1];q=((d[0]*u+d[1]*v)/axes[0])**2+((-d[0]*v+d[1]*u)/axes[1])**2
                a,b=axes*max(1.,np.sqrt(q.max()))+2;dx=X-cx;dy=Y-cy
                out|=((dx*u+dy*v)/a)**2+((-dx*v+dy*u)/b)**2<=1
            assert np.array_equal(new.proxy_ellipse(mask),out)
    result=dict(passed=True,paired_samples_per_arm=32,windows_spawn_batches_verified=16,
        common_background_texture_beta_coin_identical=True,exact_ellipse_input_pairs_identical=True,
        support_unchanged_outside_synthetic_damage=True,proxy_contains_support=True,
        independent_dense_proxy_cases=64,held_normal_synthetic_targets_identical=True,
        joint_segmentation_gradients_reach_reconstruction=norms,all_joint_gradients_finite=True,
        worker_output_sha256=worker_signatures,source_sha256={n:new.base.sha(ROOT/n) for n in new.SOURCES},
        no_real_masks_in_gradient_dataset=True,official_test_loaded=False)
    hw2.write_json(ROOT/'qa/round18_preflight.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()

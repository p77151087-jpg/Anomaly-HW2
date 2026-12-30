"""Validate paired intervention samples, native stitching and joint gradients."""
from pathlib import Path
import sys, hashlib, json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import draem_v20 as new
import numpy as np, torch
import hw2, optimize_hw2 as v2


def main():
    new.base.install_test_guard();torch.set_num_threads(4);new.parent.cv2.setNumThreads(1)
    splits=v2.read(hw2.RESULTS/'splits.json');samples={};hashes={};norms={}
    for arm in new.ARMS:
        dataset=new.InterventionDataset(splits['train_normal'],arm,42,length=32)
        samples[arm]=[dataset[i] for i in range(32)]
        for item in samples[arm]:
            a=item['augmented_image'];support=item['support'][0].astype(bool)
            assert a.shape==(3,256,256) and np.isfinite(a).all()
            assert np.array_equal(a[:,~support],item['image'][:,~support])
            assert np.all(item['anomaly_mask'][0][support]==1)
            if arm.endswith('class8'):
                assert 0<=item['source_index']<800
                assert np.array_equal(a[0],a[1]) and np.array_equal(a[1],a[2])
        loader=new.parent.DataLoader(dataset,batch_size=8,num_workers=4,worker_init_fn=new.base.worker_seed,generator=torch.Generator().manual_seed(1030))
        values={n:[] for n in ['image','augmented_image','anomaly_mask','common_signature']}
        for batch in loader:
            for n in values:values[n].extend(batch[n].numpy())
        for n,val in values.items():assert np.array_equal(np.stack(val),np.stack([x[n] for x in samples[arm]])),(arm,n)
        hashes[arm]=hashlib.sha256(np.stack(values['augmented_image']).tobytes()).hexdigest()
        batch=[x for x in samples[arm] if x['support'].any()][:2]
        x=torch.from_numpy(np.stack([b['augmented_image'] for b in batch])).cuda()
        clean=torch.from_numpy(np.stack([b['image'] for b in batch])).cuda();target=torch.from_numpy(np.stack([b['anomaly_mask'] for b in batch])).cuda()
        r,s=new.base.models(42)
        with torch.autocast('cuda',dtype=torch.bfloat16):rec=r(x);logits=s(torch.cat([rec,x],1))
        focal=new.base.FocalLoss()(logits.float().softmax(1),target)
        g=torch.autograd.grad(focal,[rec,r.encoder.block1[0].weight,s.encoder_segment.block1[0].weight],retain_graph=True)
        norms[arm]=[float(a.float().norm()) for a in g];assert all(np.isfinite(v) and v>0 for v in norms[arm])
        loss=focal+(rec.float()-clean).square().mean()+new.base.SSIM()(rec.float(),clean);loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in [*r.parameters(),*s.parameters()])
        if arm.startswith('patch'):
            p,mse=new.probabilities(r,s,splits['validation_normal'][:1],arm)
            assert p.shape==(1,512,512) and np.isfinite(p).all() and np.all((p>=0)&(p<=1)) and np.isfinite(mse).all()
        del r,s,rec,logits,loss,focal,g,x,clean,target;torch.cuda.empty_cache()
    original=new.parent.MatchedDataset(splits['train_normal'],'perlin_ellipse',42,length=32)
    for i,ref in enumerate(samples['resize_dtd']):
        expect=original[i]
        for n in ['image','augmented_image','support','anomaly_mask','common_signature']:assert np.array_equal(ref[n],expect[n]),n
        for arm in new.ARMS:
            for n in ['support','anomaly_mask','common_signature']:assert np.array_equal(ref[n],samples[arm][i][n]),(arm,n)
            assert ref['idx']==samples[arm][i]['idx']
    # Stitch an input identity without a network: dense agreement and positive coverage.
    rng=np.random.RandomState(2);full=rng.rand(512,512).astype(np.float32);acc=np.zeros_like(full);den=np.zeros_like(full);w=new.tile_weight()
    for y in (0,128,256):
        for x in (0,128,256):acc[y:y+256,x:x+256]+=full[y:y+256,x:x+256]*w;den[y:y+256,x:x+256]+=w
    assert np.all(den>0) and np.allclose(acc/den,full,atol=2e-7,rtol=0)
    protocol=new.prepare()
    result=dict(passed=True,paired_samples=32,control_matches_frozen_round18=True,windows_workers_reproduce_main_process=True,
        support_target_and_reference_sampling_match=True,fit_only_source=True,native_stitch_identity_verified=True,joint_gradients=norms,
        worker_input_sha256=hashes,source_sha256=protocol['source_sha256'],official_test_loaded=False,
        graph_coverage='Transport closed; bounded exact-source fallback, no fresh graph generation claim')
    hw2.write_json(ROOT/'qa/round20_preflight.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()

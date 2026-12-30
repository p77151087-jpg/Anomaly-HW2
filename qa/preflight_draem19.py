"""Check matched RGB/gray samples, Windows workers and joint gradients."""
from pathlib import Path
import sys, hashlib, json
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import draem_v19 as new
import numpy as np, torch
import hw2, optimize_hw2 as v2


def main():
    new.base.install_test_guard(); torch.set_num_threads(4); new.parent.cv2.setNumThreads(1)
    splits=v2.read(hw2.RESULTS/'splits.json'); samples={}; hashes={}; norms={}
    for arm in new.ARMS:
        dataset=new.ColorDataset(splits['train_normal'],arm,42,length=32)
        samples[arm]=[dataset[i] for i in range(32)]
        for item in samples[arm]:
            a=item['augmented_image']; mask=item['support'][0].astype(bool)
            assert a.shape==(3,256,256) and np.isfinite(a).all() and a.min()>=0 and a.max()<=1
            assert np.array_equal(a[:,~mask],item['image'][:,~mask])
            if arm=='gray':
                assert np.array_equal(a[0],a[1]) and np.array_equal(a[1],a[2])
                rgb=item['reference_rgb_image']; gray=.114*rgb[0]+.587*rgb[1]+.299*rgb[2]
                assert np.allclose(a[0,mask],gray[mask],atol=2e-7,rtol=0)
            else:
                assert np.array_equal(a,item['reference_rgb_image'])
        loader=new.parent.DataLoader(dataset,batch_size=8,num_workers=4,worker_init_fn=new.base.worker_seed,generator=torch.Generator().manual_seed(1030))
        loaded=[]; rgb=[]; targets=[]; common=[]
        for batch in loader:
            loaded.extend(batch['augmented_image'].numpy()); rgb.extend(batch['reference_rgb_image'].numpy())
            targets.extend(batch['anomaly_mask'].numpy()); common.extend(batch['common_signature'].numpy())
        for name,values in [('augmented_image',loaded),('reference_rgb_image',rgb),('anomaly_mask',targets),('common_signature',common)]:
            assert np.array_equal(np.stack(values),np.stack([x[name] for x in samples[arm]])),(arm,name)
        hashes[arm]=hashlib.sha256(np.stack(loaded).tobytes()).hexdigest()
        held=new.ColorDataset(splits['validation_normal'],arm,42,length=32)
        assert all(np.array_equal(dataset[i]['anomaly_mask'],held[i]['anomaly_mask']) for i in range(32))
        batch=[x for x in samples[arm] if x['support'].any()][:2]
        a=torch.from_numpy(np.stack([x['augmented_image'] for x in batch])).cuda()
        clean=torch.from_numpy(np.stack([x['image'] for x in batch])).cuda(); target=torch.from_numpy(np.stack([x['anomaly_mask'] for x in batch])).cuda()
        r,s=new.base.models(42)
        with torch.autocast('cuda',dtype=torch.bfloat16):rec=r(a); logits=s(torch.cat([rec,a],1))
        focal=new.base.FocalLoss()(logits.float().softmax(1),target)
        gradients=torch.autograd.grad(focal,[rec,r.encoder.block1[0].weight,s.encoder_segment.block1[0].weight],retain_graph=True)
        values=[float(x.float().norm()) for x in gradients]; assert all(np.isfinite(x) and x>0 for x in values); norms[arm]=values
        loss=focal+(rec.float()-clean).square().mean()+new.base.SSIM()(rec.float(),clean);loss.backward()
        assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in [*r.parameters(),*s.parameters()])
        del r,s,rec,logits,gradients,loss,focal,a,clean,target; torch.cuda.empty_cache()
    changed=0
    for rgb,gray in zip(samples['rgb'],samples['gray']):
        for name in ['image','anomaly_mask','support','common_signature','reference_rgb_image']:
            assert np.array_equal(rgb[name],gray[name]),name
        for name in ['idx','dtd','key']:assert rgb[name]==gray[name]
        changed+=not np.array_equal(rgb['augmented_image'],gray['augmented_image'])
    assert changed>0
    prior=new.parent.MatchedDataset(splits['train_normal'],'perlin_ellipse',42,length=32)
    for i,rgb in enumerate(samples['rgb']):
        expected=prior[i]
        for name in ['image','augmented_image','support','anomaly_mask','common_signature']:
            assert np.array_equal(rgb[name],expected[name])
    protocol=new.prepare()
    result=dict(passed=True,paired_samples=32,grayscale_intervention_only=True,reference_rgb_matches_round18=True,
        independent_luminance_check=True,windows_workers_reproduce_main_process=True,changed_samples=changed,
        unchanged_backgrounds_support_targets_rng=True,joint_gradients=norms,all_joint_gradients_finite=True,
        worker_input_sha256=hashes,source_sha256=protocol['source_sha256'],official_test_loaded=False,
        graph_coverage='MCP transport closed; exact dependency source and runtime preflight used; no current generation claim')
    hw2.write_json(ROOT/'qa/round19_preflight.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()

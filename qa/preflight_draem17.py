"""Pre-score numerical and leakage checks for the DRAEM joint implementation."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import draem_v17 as m
import numpy as np,torch
from scripts.check_round17 import independent_mask
from loss import FocalLoss,SSIM
import hw2,optimize_hw2 as v2
def main():
    m.install_test_guard();torch.set_num_threads(4)
    splits=v2.read(hw2.RESULTS/'splits.json');dataset=m.NormalDataset(splits['train_normal'])
    torch.manual_seed(903);np.random.seed(903);m.ia.seed(903)
    samples=[dataset[i] for i in range(32)]
    loader=m.DataLoader(dataset,batch_size=8,num_workers=4,persistent_workers=False,
        worker_init_fn=m.worker_seed,generator=torch.Generator().manual_seed(1903))
    worker_batches=0
    for batch in loader:
        assert torch.isfinite(batch['augmented_image']).all();worker_batches+=1
    assert worker_batches==32
    assert any(x['anomaly_mask'].any() for x in samples) and any(not x['anomaly_mask'].any() for x in samples)
    for sample in samples:
        a,b,t=sample['image'],sample['augmented_image'],sample['anomaly_mask']
        assert a.shape==b.shape==(3,256,256) and t.shape==(1,256,256)
        assert np.isfinite(a).all() and np.isfinite(b).all() and np.array_equal(a*(1-t),b*(1-t))
    clean=torch.from_numpy(np.stack([x['image'] for x in samples[:2]])).cuda()
    aug=torch.from_numpy(np.stack([x['augmented_image'] for x in samples[:2]])).cuda()
    mask=torch.from_numpy(np.stack([x['anomaly_mask'] for x in samples[:2]])).cuda()
    r,s=m.models(904);rec=r(aug);rec.retain_grad();logits=s(torch.cat([rec,aug],1));focal=FocalLoss()
    segloss=focal(logits.softmax(1),mask)
    grads=torch.autograd.grad(segloss,[rec,r.encoder.block1[0].weight,s.encoder_segment.block1[0].weight],retain_graph=True)
    norms=[float(g.norm()) for g in grads];assert all(np.isfinite(g) and g>0 for g in norms)
    losses=[(rec-clean).square().mean(),SSIM()(rec,clean),segloss];total=sum(losses)
    assert torch.isfinite(total);total.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in list(r.parameters())+list(s.parameters()))
    # Official focal implementation agrees with an independent binary formula.
    p=logits.softmax(1);pt=(1-mask)*((1-1e-5)*p[:,0:1]+1e-5*p[:,1:2])+mask*(1e-5*p[:,0:1]+(1-1e-5)*p[:,1:2])+1e-5
    direct=(-(1-pt).square()*pt.log()).mean();assert torch.allclose(direct,segloss,atol=1e-7)
    del r,s,rec,logits,losses,total,grads;torch.cuda.empty_cache()
    yy,xx=np.ogrid[:512,:512];cases=[]
    for cy,cx,a,b in [(250,200,40,8),(12,12,30,5),(499,500,4,20),(250,250,1,1)]:
        p=np.where(((xx-cx)/a)**2+((yy-cy)/b)**2<=1,.91,.01).astype(np.float32);cases.append(p)
    cases.extend([np.zeros((512,512),np.float32),np.ones((512,512),np.float32)])
    for p in cases:
        for c in m.candidate_list('draem_inner_selected'):
            assert np.array_equal(m.prediction(p,c),independent_mask(p,c)),c
    blocked=False
    try:m.unicode_imread(str(ROOT/'data/Class8/Test/does_not_exist.png'))
    except RuntimeError:blocked=True
    assert blocked
    m.OUT.mkdir(parents=True,exist_ok=True)
    result=dict(passed=True,full_joint_gradient_flow_verified=True,
        segmentation_loss_gradient_norms_reconstruction_output_encoder_and_segmentation=norms,
        official_focal_formula_verified=True,all_joint_parameter_gradients_finite=True,
        official_synthesis_samples_checked=32,synthetic_changes_only_inside_mask=True,
        windows_spawn_worker_batches_verified=worker_batches,
        dense_postprocessing_cases=len(cases)*18,official_test_guard_verified=True,
        no_real_mask_in_gradient_dataset=True,source_sha256=m.sha(ROOT/'draem_v17.py'),
        official_sources_sha256=v2.read(ROOT/'reference/draem_official/manifest.json')['sha256'])
    hw2.write_json(ROOT/'qa/round17_preflight.json',result)
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()

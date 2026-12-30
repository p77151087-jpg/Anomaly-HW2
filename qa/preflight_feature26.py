"""Pre-score checks for frozen feature extraction, small AE and spatial scoring."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scipy.ndimage import zoom
import feature_ae_v26 as new

def main():
    new.guard();p=new.prepare();device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    new.hw2.seed_everything(42);encoder=new.load_encoder(device);before=new.base.controls.weights_sha(encoder.state_dict())
    record=new.v2.read(new.hw2.RESULTS/'splits.json')['train_normal'][0]
    x,_=new.hw2.load_arrays([record],512,masks=False);x=torch.from_numpy(x).to(device)
    f=new.features(encoder,x);a=encoder.encoder[:8](x);b=encoder.encoder[8:12](a)
    expected=torch.cat([a,torch.nn.functional.interpolate(b,size=(128,128),mode='bilinear',align_corners=False)],1)
    assert f.shape==(1,96,128,128) and torch.equal(f,expected) and not f.requires_grad
    assert all(not q.requires_grad and q.grad is None for q in encoder.parameters())
    indices=new.sample_indices(0);assert len(set(indices.tolist()))==512 and np.all((indices//128>=2)&(indices//128<126)&(indices%128>=2)&(indices%128<126))
    sample=new.sampled(f[0],0);manual=f[0].cpu().numpy().reshape(96,-1)[:,indices].T
    assert np.array_equal(sample,manual)
    model=new.FeatureAE().to(device);assert sum(q.numel() for q in model.parameters())==10960
    z=torch.from_numpy(sample).to(device);loss=(model(z)-z).square().mean();loss.backward()
    assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in model.parameters())
    assert sum(float(q.grad.abs().sum()) for q in model.parameters())>0
    assert before==new.base.controls.weights_sha(encoder.state_dict()) and all(q.grad is None for q in encoder.parameters())
    # Pointwise vectors preserve every spatial position; no flattening of the image.
    v=torch.rand((2,3,4,96),device=device);assert torch.equal(model(v).reshape(-1,96),model(v.reshape(-1,96)))
    square=np.random.default_rng(26).random((32,32),dtype=np.float32)
    gpu=torch.nn.functional.interpolate(torch.from_numpy(square)[None,None].to(device),size=(128,128),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
    reference=zoom(square,4,order=1,mode='nearest',grid_mode=True,prefilter=False)
    error=float(np.max(np.abs(gpu-reference)));assert error<2e-6
    pixel=np.ones((512,512),np.float32);feature=2*pixel
    result=new.blend(pixel,feature,3,.1);assert np.allclose(result[8:-8,8:-8],1.5) and not result[:8].any() and not result[:,:8].any()
    blocked=False
    try:open(new.ROOT/'data/Class8/Test/0001.PNG','rb')
    except RuntimeError as exc:blocked='Round26 forbids' in str(exc)
    assert blocked
    empty=new.fit_models([dict(components=[])],[0],p['geometry_config']);assert not new.multi.predict({'components':[]},empty,p['geometry_config']).any()
    r=dict(passed=True,input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),frozen_encoder_no_grad_verified=True,
        spatial_features_shape=list(f.shape),pointwise_spatial_equivalence_verified=True,feature_ae_parameters=10960,
        independent_sampling_verified=True,independent_bilinear_max_error=error,feature_gradient_finite=True,
        score_blend_and_border_verified=True,test_guard_verified=True,official_test_loaded=False)
    new.hw2.write_json(new.OUT/'preflight.json',r);print(json.dumps(r),flush=True)
if __name__=='__main__':main()

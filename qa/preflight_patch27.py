"""Pre-F1 checks of frozen pretrained features and image-excluded nearest distance."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scipy.ndimage import zoom
import patch_memory_v27 as new

@torch.inference_mode()
def main():
    new.guard();p=new.prepare();new.hw2.seed_everything(42);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=new.load_encoder(device)
    before=new.base.controls.weights_sha(model.state_dict());x,_=new.hw2.load_arrays(new.v2.read(new.hw2.RESULTS/'splits.json')['train_normal'][:1],512,masks=False)
    x=torch.from_numpy(x).to(device);f=new.features(model,x);assert f.shape==(1,192,128,128) and not f.requires_grad
    z=(x.repeat(1,3,1,1)-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    a=model.layer1(model.maxpool(model.relu(model.bn1(model.conv1(z)))));b=model.layer2(a)
    expected=torch.cat([torch.nn.functional.avg_pool2d(a,3,1,1),torch.nn.functional.interpolate(torch.nn.functional.avg_pool2d(b,3,1,1),size=(128,128),mode='bilinear',align_corners=False)],1)
    assert torch.equal(f,expected) and all(not p.requires_grad and p.grad is None for p in model.parameters())
    q=torch.tensor([[0.,0.],[3.,4.]],device=device);bank=torch.tensor([[0.,0.],[6.,8.],[3.,4.]],device=device);owner=torch.tensor([0,1,0],device=device)
    assert torch.allclose(new.nearest(q,bank),torch.zeros(2,device=device))
    excluded=new.nearest(q,bank,owner,0).cpu().numpy();assert np.allclose(excluded,[np.sqrt(50),np.sqrt(12.5)])
    indices=new.sample_indices(0);assert len(set(indices.tolist()))==64 and np.all((indices//128>=2)&(indices//128<126)&(indices%128>=2)&(indices%128<126))
    square=np.random.default_rng(27).random((128,128),dtype=np.float32)
    up=torch.nn.functional.interpolate(torch.from_numpy(square)[None,None].to(device),size=(512,512),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
    error=float(np.max(np.abs(up-zoom(square,4,order=1,mode='nearest',grid_mode=True,prefilter=False))));assert error<2e-6
    fused=new.fused(np.ones((512,512),np.float32),np.full((512,512),3,np.float32),dict(normalizer=2,tail_offset_q99=1),.1)
    assert np.allclose(fused[8:-8,8:-8],1.3) and not fused[:8].any() and not fused[:,:8].any()
    blocked=False
    try:open(new.ROOT/'data/Class8/Test/0001.PNG','rb')
    except RuntimeError as exc:blocked='Round27 forbids' in str(exc)
    assert blocked and before==new.base.controls.weights_sha(model.state_dict())
    result=dict(passed=True,input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),frozen_pretrained_encoder_verified=True,spatial_features_shape=list(f.shape),
        nearest_self_and_image_exclusion_verified=True,independent_sampling_verified=True,independent_bilinear_max_error=error,score_tail_blend_border_verified=True,test_guard_verified=True,official_test_loaded=False)
    new.hw2.write_json(new.OUT/'preflight.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()

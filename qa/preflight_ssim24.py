"""Freeze and test SSIM math, gradients, data isolation and matched controls before F1."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
import ssim_v24 as new

def independent(x,y):
    x=np.asarray(x,np.float64);y=np.asarray(y,np.float64)
    smooth=lambda z:gaussian_filter(z,sigma=1.5,radius=5,mode='mirror')
    a,b=smooth(x),smooth(y);vx=np.maximum(smooth(x*x)-a*a,0);vy=np.maximum(smooth(y*y)-b*b,0);cov=smooth(x*y)-a*b
    sim=((2*a*b+.0001)*(2*cov+.0009))/((a*a+b*b+.0001)*(vx+vy+.0009))
    return np.clip((1-sim)/2,0,1)
def main():
    new.guard();p=new.prepare();device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rng=np.random.default_rng(2424);x=rng.random((32,32),dtype=np.float32);y=rng.random((32,32),dtype=np.float32)
    xx=torch.from_numpy(x[None,None]).to(device);yy=torch.from_numpy(y[None,None]).to(device)
    measured=new.dssim(xx,yy)[0,0].cpu().numpy();error=float(np.max(np.abs(measured-independent(x,y))));assert error<2e-5
    identical=float(new.dssim(xx,xx).max());assert identical<1e-6
    new.hw2.seed_everything(42);model=new.controls.DropoutAutoencoder(0.).to(device)
    control=new.v2.read(new.directory('mse',42)/'training_result.json');assert new.controls.weights_sha(model.state_dict())==control['initial_weights_sha256']
    sample,_=new.hw2.load_arrays(new.v2.read(new.hw2.RESULTS/'splits.json')['train_normal'][:1],512,masks=False)
    t=torch.from_numpy(sample).to(device);pred=model(t)
    terms=[torch.nn.functional.mse_loss(pred,t),new.dssim(pred,t).mean()];gradient_norms=[]
    for term in terms:
        gradients=torch.autograd.grad(term,list(model.parameters()),retain_graph=True)
        norm=float(torch.sqrt(sum(g.square().sum() for g in gradients)));assert np.isfinite(norm) and norm>0;gradient_norms.append(norm)
    blocked=False
    try:open(new.ROOT/'data/Class8/Test/0001.PNG','rb')
    except RuntimeError as e:blocked='Round24 forbids' in str(e)
    assert blocked
    normal=np.load(new.NORMAL_SOURCE/'normal_images.npy',mmap_mode='r')
    records=new.v2.read(new.hw2.RESULTS/'splits.json')['train_normal'][:128]
    fresh,_=new.hw2.load_arrays([records[i] for i in [0,127]],512,masks=False);assert np.array_equal(fresh[:,0],normal[[0,127]])
    cfg=p['geometry_config'];model=new.fit_models([dict(components=[])],[0],cfg);assert not new.multi.predict({'components':[]},model,cfg).any()
    r=dict(passed=True,input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),ssim_independent_max_error=error,
        identity_dssim_max=identical,mse_and_dssim_gradient_norms=gradient_norms,matched_initialization=True,
        calibration_normal_images_exact=True,empty_training_policy_checked=True,test_guard_verified=True,official_test_loaded=False)
    new.hw2.write_json(new.OUT/'preflight.json',r);print(json.dumps(r),flush=True)
if __name__=='__main__':main()

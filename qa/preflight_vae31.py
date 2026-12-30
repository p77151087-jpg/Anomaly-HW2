"""Independent KL, pathwise gradient and full-resolution VAE checks."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import vae_v31 as new

def mathematical_checks():
    mu=torch.tensor([-.2,.5,1.1],dtype=torch.float64,requires_grad=True)
    lv=torch.tensor([-.6,.1,.8],dtype=torch.float64,requires_grad=True)
    actual=new.kl_divergence(mu,lv)
    reference=torch.distributions.kl_divergence(torch.distributions.Normal(mu,torch.exp(.5*lv)),torch.distributions.Normal(torch.zeros_like(mu),torch.ones_like(mu))).mean()
    assert torch.allclose(actual,reference,rtol=1e-12,atol=1e-12)
    gm,gl=torch.autograd.grad(actual,(mu,lv),retain_graph=True)
    assert torch.allclose(gm,mu/3) and torch.allclose(gl,.5*(lv.exp()-1)/3)
    zero=new.kl_divergence(torch.zeros_like(mu),torch.zeros_like(lv));assert zero.item()==0 and actual.item()>0
    z=new.reparameterize(mu,lv,3120);assert torch.equal(z,new.reparameterize(mu,lv,3120)) and not torch.equal(z,new.reparameterize(mu,lv,3121))
    eps=(z.detach()-mu.detach())/torch.exp(.5*lv.detach());zm,zl=torch.autograd.grad(z.sum(),(mu,lv))
    assert torch.allclose(zm,torch.ones_like(mu)) and torch.allclose(zl,.5*torch.exp(.5*lv)*eps)
    return dict(kl_reference_max_error=float(abs(actual-reference).detach()),analytic_kl_gradients_verified=True,reparameterization_pathwise_gradients_verified=True,zero_kl_and_seed_reproducibility_verified=True)

def main():
    new.guard();new.precision();math=mathematical_checks();p=new.prepare();new.hw2.seed_everything(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=new.SpatialVAE().to(device)
    assert not any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())
    records=new.v2.read(new.hw2.RESULTS/'splits.json')['train_normal'][:2];images,_=new.hw2.load_arrays(records,512,masks=False)
    x=torch.from_numpy(images).to(device);mu,lv=model.encode(x);assert list(mu.shape)==[2,16,32,32]
    pred=model.decode(new.reparameterize(mu,lv,3120));loss=(pred-x).square().mean()+.0001*new.kl_divergence(mu,lv);loss.backward()
    assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in model.parameters())
    variance_gradient=sum(float(q.grad.abs().sum()) for q in model.logvar.parameters());assert variance_gradient>0
    model.eval()
    with torch.no_grad():
        first=model(x);second=model(x);repeat_error=float((first-second).abs().max())
        assert torch.allclose(first,second,rtol=3e-6,atol=1e-7),repeat_error
    model.zero_grad(set_to_none=True);(model(x)-x).square().mean().backward()
    assert all(q.grad is None for q in model.logvar.parameters()) and all(q.grad is not None for name,q in model.named_parameters() if not name.startswith('logvar.'))
    blocked=False
    try:open(new.ROOT/'data/Class8/Test/0001.PNG','rb')
    except RuntimeError as e:blocked='Round31 forbids' in str(e)
    assert blocked
    result=dict(passed=True,input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),**math,parameters=sum(q.numel() for q in model.parameters()),full_size_shape=list(mu.shape),finite_training_gradients=True,variance_head_gradient_l1=variance_gradient,deterministic_mean_inference_verified=True,repeat_inference_max_error=repeat_error,repeat_rtol=3e-6,repeat_atol=1e-7,unused_control_variance_head_verified=True,test_guard_verified=True,official_test_loaded=False)
    new.hw2.write_json(new.OUT/'preflight.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()

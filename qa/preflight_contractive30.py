"""Exact small-Jacobian checks, parameter gradients and full-size CUDA preflight."""
from pathlib import Path
import itertools,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn
import contractive_v30 as new


def mathematical_checks():
    # Averaging every Rademacher output probe exactly recovers the Frobenius norm.
    a=torch.tensor([[.2,-.3,.7],[.5,.1,-.4]],dtype=torch.float64,requires_grad=True)
    x=torch.tensor([[.1,.4,-.2],[.2,-.1,.3]],dtype=torch.float64,requires_grad=True)
    z=x@a.T;values=[]
    for signs in itertools.product([-1.,1.],repeat=2):
        v=torch.tensor(signs,dtype=x.dtype).expand_as(z)
        values.append(new.contractive(z,x,v,True))
    estimate=torch.stack(values).mean();exact=a.square().sum()/2
    assert torch.allclose(estimate,exact,rtol=1e-12,atol=1e-12)
    derivative=torch.autograd.grad(estimate,a)[0];assert torch.allclose(derivative,a,rtol=1e-12,atol=1e-12)
    # Tiny nonlinear convolution: independently enumerate its explicit Jacobian.
    torch.manual_seed(301);model=nn.Sequential(nn.Conv2d(1,1,1),nn.Tanh()).double()
    x=torch.tensor([[[[.1,.3],[-.2,.7]]]],dtype=torch.float64,requires_grad=True);z=model(x)
    exact_j=torch.autograd.functional.jacobian(model,x).reshape(4,4)
    probes=[]
    for signs in itertools.product([-1.,1.],repeat=4):
        probes.append(new.contractive(z,x,torch.tensor(signs,dtype=x.dtype).reshape_as(z),True))
    calculated=torch.stack(probes).mean();reference=exact_j.square().sum()/4
    assert torch.allclose(calculated,reference,rtol=1e-12,atol=1e-12)
    direction=torch.tensor([[[[.3,-.1],[.2,.4]]]],dtype=x.dtype);v=torch.tensor([[[[1.,-1.],[-1.,1.]]]],dtype=x.dtype)
    derivative=torch.autograd.grad((z*v).sum(),x)[0];eps=1e-5
    fd=((model(x+eps*direction)-model(x-eps*direction))*v).sum()/(2*eps)
    assert torch.allclose((derivative*direction).sum(),fd,rtol=1e-7,atol=1e-9)
    return dict(exact_linear_norm_error=float((estimate-exact).abs().detach()),exact_nonlinear_norm_error=float((calculated-reference).abs().detach()),finite_difference_error=float(((derivative*direction).sum()-fd).abs().detach()),exact_parameter_gradient_verified=True)


def main():
    new.guard();new.precision();math=mathematical_checks();p=new.prepare();new.hw2.seed_everything(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=new.controls.DropoutAutoencoder(0.).to(device)
    assert sum(q.numel() for q in model.parameters())==518129
    assert not any(isinstance(m,nn.modules.batchnorm._BatchNorm) for m in model.modules())
    records=new.v2.read(new.hw2.RESULTS/'splits.json')['train_normal'][:2];images,_=new.hw2.load_arrays(records,512,masks=False)
    x=torch.from_numpy(images).to(device).requires_grad_(True);z=model.encoder(x);mse=(model.decoder(z)-x).square().mean()
    v=new.probe_like(z,123);assert torch.equal(v,new.probe_like(z,123)) and set(v.unique().tolist())=={-1.,1.}
    penalty=new.contractive(z,x,v,True);grads=torch.autograd.grad(penalty,tuple(model.encoder.parameters()),retain_graph=True,allow_unused=True)
    norm=sum(float(g.detach().abs().sum()) for g in grads if g is not None);assert norm>0 and all(torch.isfinite(g).all() for g in grads if g is not None)
    # Batch separability is needed for the per-image normalization.
    manual=0.
    for i in range(len(x)):
        xi=x[i:i+1].detach().clone().requires_grad_(True);zi=model.encoder(xi)
        manual+=float(new.contractive(zi,xi,v[i:i+1],False).detach())/len(x)
    assert np.isclose(manual,float(penalty.detach()),rtol=2e-5,atol=1e-12)
    loss=mse+p['lambdas'][1]*penalty;loss.backward();assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in model.parameters())
    blocked=False
    try:open(new.ROOT/'data/Class8/Test/0001.PNG','rb')
    except RuntimeError as e:blocked='Round30 forbids' in str(e)
    assert blocked
    result=dict(passed=True,input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),**math,full_size_penalty=float(penalty.detach()),encoder_penalty_gradient_l1=norm,full_size_shape=list(z.shape),finite_training_gradients=True,batch_separability_verified=True,probe_reproducibility_verified=True,test_guard_verified=True,official_test_loaded=False)
    new.hw2.write_json(new.OUT/'preflight.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()

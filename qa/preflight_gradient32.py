"""Independent spatial Sobel arithmetic and parameter-gradient preflight."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import gradient_v32 as new

def independent_numpy(error):
    """Explicit neighbors; no convolution, torch loss or scipy Sobel."""
    x=np.asarray(error,np.float64);terms=[]
    for scale in [1,2,4]:
        n,c,h,w=x.shape
        e=x if scale==1 else x.reshape(n,c,h//scale,scale,w//scale,scale).mean((3,5))
        q=np.pad(e,((0,0),(0,0),(1,1),(1,1)),mode='reflect')
        gx=(-q[:,:,:-2,:-2]+q[:,:,:-2,2:]-2*q[:,:,1:-1,:-2]+2*q[:,:,1:-1,2:]-q[:,:,2:,:-2]+q[:,:,2:,2:])/8
        gy=(-q[:,:,:-2,:-2]-2*q[:,:,:-2,1:-1]-q[:,:,:-2,2:]+q[:,:,2:,:-2]+2*q[:,:,2:,1:-1]+q[:,:,2:,2:])/8
        terms.append(float(((gx*gx+gy*gy)/2).mean()))
    return float(np.mean(terms))

def mathematical_checks():
    torch.manual_seed(3220);prediction=torch.randn(2,1,8,8,dtype=torch.float64,requires_grad=True);target=torch.randn_like(prediction)
    loss=new.gradient_loss(prediction,target);reference=independent_numpy((prediction-target).detach().numpy())
    assert np.isclose(float(loss.detach()),reference,rtol=1e-12,atol=1e-12)
    assert float(new.gradient_loss(prediction,prediction))==0
    assert float(new.gradient_loss(torch.ones_like(prediction),torch.zeros_like(prediction)))==0
    direction=torch.randn_like(prediction);derivative=torch.autograd.grad(loss,prediction)[0];epsilon=1e-6
    fd=(new.gradient_loss(prediction+epsilon*direction,target)-new.gradient_loss(prediction-epsilon*direction,target))/(2*epsilon)
    assert torch.allclose((derivative*direction).sum(),fd,rtol=1e-7,atol=1e-9)
    return dict(independent_float64_loss_error=abs(float(loss.detach())-reference),directional_derivative_error=float(abs((derivative*direction).sum()-fd).detach()),identity_and_constant_error_zero_verified=True)

def main():
    new.guard();new.precision();new.hw2.seed_everything(42);math=mathematical_checks();p=new.prepare()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=new.controls.DropoutAutoencoder(0.).to(device)
    images,_=new.hw2.load_arrays(new.v2.read(new.hw2.RESULTS/'splits.json')['train_normal'][:2],512,masks=False)
    x=torch.from_numpy(images).to(device);pred=model(x);penalty=new.gradient_loss(pred,x);reference=independent_numpy((pred-x).detach().cpu().numpy())
    assert np.isclose(float(penalty.detach()),reference,rtol=3e-6,atol=1e-12)
    g=torch.autograd.grad(penalty,tuple(model.encoder.parameters()),retain_graph=True);norm=sum(float(v.abs().sum()) for v in g);assert norm>0 and all(torch.isfinite(v).all() for v in g)
    ((pred-x).square().mean()+p['lambdas'][1]*penalty).backward();assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in model.parameters())
    model.eval()
    with torch.no_grad():
        a=model(x);b=model(x);repeat_error=float((a-b).abs().max());assert torch.allclose(a,b,rtol=3e-6,atol=1e-7)
    blocked=False
    try:open(new.ROOT/'data/Class8/Test/0001.PNG','rb')
    except RuntimeError as e:blocked='Round32 forbids' in str(e)
    assert blocked
    result=dict(passed=True,input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),**math,full_size_loss_relative_error=abs(float(penalty.detach())-reference)/reference,encoder_gradient_l1=norm,finite_parameter_gradients=True,repeat_inference_max_error=repeat_error,test_guard_verified=True,official_test_loaded=False)
    new.hw2.write_json(new.OUT/'preflight.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()

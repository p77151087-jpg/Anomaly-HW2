"""Pre-F1 mask coverage, hidden-target isolation, masked loss and controls check."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import inpaint_v28 as new

def main():
    new.guard();p=new.prepare();new.hw2.seed_everything(42);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');model=new.controls.DropoutAutoencoder(0.).to(device)
    assert new.controls.weights_sha(model.state_dict())==new.v2.read(new.matched(42)/'training_result.json')['initial_weights_sha256']
    assert sum(q.numel() for q in model.parameters())==518129
    yy,xx=np.mgrid[:512,:512];coverage=0
    for dy,dx in [(0,0),(8,8),(3,11)]:
        masks=[]
        for phase in range(4):
            m=new.phase_mask([phase],[dy],[dx],device);ref=(2*((yy+dy)//16%2)+(xx+dx)//16%2)==phase
            assert np.array_equal(m[0,0].cpu().numpy(),ref) and int(m.sum())==512*512//4;masks.append(m);coverage+=1
        assert torch.all(torch.stack(masks).sum(0)==1)
    x=torch.rand((2,1,512,512),device=device);mask=new.phase_mask([0,3],[3,7],[11,5],device);altered=torch.where(mask,x+100,x)
    assert torch.equal(new.hidden_input(x,mask),new.hidden_input(altered,mask))
    prediction=model(new.hidden_input(x,mask));loss=new.objective(prediction,x,mask);ref=float(np.square((prediction.detach()-x).cpu().numpy())[mask.cpu().numpy()].mean())
    assert abs(float(loss.detach())-ref)<1e-7;loss.backward();assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in model.parameters())
    model.eval();restored=new.reconstruct(model,x[:1]);assert restored.shape==x[:1].shape and torch.isfinite(restored).all()
    blocked=False
    try:open(new.ROOT/'data/Class8/Test/0001.PNG','rb')
    except RuntimeError as exc:blocked='Round28 forbids' in str(exc)
    assert blocked
    result=dict(passed=True,input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),independent_mask_cases=coverage,complete_complementary_coverage=True,hidden_target_isolation_verified=True,
        masked_loss_formula_verified=True,finite_gradients=True,matched_initialization_verified=True,parameters=518129,eight_pass_output_shape=list(restored.shape),test_guard_verified=True,official_test_loaded=False)
    new.hw2.write_json(new.OUT/'preflight.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()

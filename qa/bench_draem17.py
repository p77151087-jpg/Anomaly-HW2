from pathlib import Path
import sys,time,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.cache/draem17deps'));sys.path.insert(0,str(ROOT/'reference/draem_official'))
import torch
from model_unet import ReconstructiveSubNetwork,DiscriminativeSubNetwork
from loss import SSIM,FocalLoss
torch.set_num_threads(4)
r=ReconstructiveSubNetwork().cuda();s=DiscriminativeSubNetwork(6,2).cuda()
print('parameters',sum(p.numel() for p in r.parameters()),sum(p.numel() for p in s.parameters()),flush=True)
o=torch.optim.Adam([*r.parameters(),*s.parameters()],lr=1e-4);ssim=SSIM();focal=FocalLoss()
records=[]
for batch in [4,8]:
    try:
        torch.cuda.reset_peak_memory_stats();x=torch.rand(batch,3,256,256,device='cuda');y=(torch.rand(batch,1,256,256,device='cuda')>.95).float()
        start=time.time()
        for _ in range(4):
            o.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                a=r(x);z=s(torch.cat([a,x],1))
            loss=(a.float()-x).square().mean()+ssim(a.float(),x)+focal(z.float().softmax(1),y)
            loss.backward();o.step();torch.cuda.synchronize()
        row=dict(batch=batch,step_seconds=(time.time()-start)/4,peak_GB=torch.cuda.max_memory_allocated()/1e9,finite=bool(torch.isfinite(loss)))
        records.append(row);print(row,flush=True)
    except torch.OutOfMemoryError:
        records.append(dict(batch=batch,out_of_memory=True));print('OOM',batch,flush=True)
        o.zero_grad(set_to_none=True);torch.cuda.empty_cache()
(ROOT/'qa/round17_benchmark.json').write_text(json.dumps(records,indent=2))

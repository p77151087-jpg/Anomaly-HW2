"""Supplementary exact-fold, finite-weight and normal-MSE verification."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import draem_v17 as m
import numpy as np,torch
from sklearn.model_selection import StratifiedKFold,train_test_split
import hw2,optimize_hw2 as v2,unet_v14 as old
from model_unet import ReconstructiveSubNetwork
@torch.inference_mode()
def reconstruction_mse(model,records):
    result=[];model.eval()
    for start in range(0,len(records),8):
        x=np.stack([(m.cv2.resize(m.cv2.imread(str(ROOT/r['image'])),(256,256)).astype(np.float32)/255.).transpose(2,0,1) for r in records[start:start+8]])
        x=torch.from_numpy(x).cuda();a=model(x);assert torch.isfinite(a).all()
        result.extend((a-x).square().mean((1,2,3)).cpu().numpy().tolist())
    return np.asarray(result,np.float64)
def main():
    m.install_test_guard();torch.set_num_threads(4);v=v2.read(m.OUT/'verification.json');p=m.prepare();labels=np.r_[np.zeros(200,int),np.ones(150,int)]
    folds=0;weights=0
    for seed in v['neural_initializations']:
        for fs in m.FOLD_SEEDS:
            report=v2.read(m.OUT/f'seed{seed}'/f'validation_{fs}.json');base=v2.read(old.prior.OUT/'baseline'/f'validation_{fs}.json')
            for f,reference,(fit,held) in zip(report['folds'],base['folds'],StratifiedKFold(5,shuffle=True,random_state=fs).split(np.arange(350),labels)):
                a,b=train_test_split(fit,test_size=.25,random_state=fs+f['fold'],stratify=labels[fit])
                assert fit.tolist()==f['fitting_indices']==reference['fitting_indices']
                assert held.tolist()==f['held_out_indices']==reference['held_out_indices']
                assert a.tolist()==f['inner_fitting_indices'] and b.tolist()==f['inner_validation_indices'];folds+=1
        for epoch in range(10,101,10):
            cp=torch.load(m.OUT/f'seed{seed}/epoch{epoch}.pt',map_location='cpu',weights_only=False)
            for key in ['reconstruction','segmentation']:
                assert all(torch.isfinite(t).all() for t in cp[key].values());weights+=1
            del cp
    splits=v2.read(hw2.RESULTS/'splits.json');records=[]
    for seed in v['neural_initializations']:
        cp=torch.load(m.OUT/f'seed{seed}/epoch100.pt',map_location='cpu',weights_only=False)
        model=ReconstructiveSubNetwork().cuda();model.load_state_dict(cp['reconstruction']);del cp
        train=reconstruction_mse(model,splits['train_normal']);held=reconstruction_mse(model,splits['validation_normal'])
        saved=v2.read(m.OUT/f'seed{seed}/normal_reconstruction.json');table=v2.read(m.OUT/f'seed{seed}/epoch100_table.json')
        assert np.array_equal(train,saved['training_mse']) and np.array_equal(held,saved['validation_mse']) and np.array_equal(held,table['normal_validation_mse'])
        assert float(train.mean())==saved['train_mean'] and float(held.mean())==saved['validation_mean']
        assert float(held.mean()/train.mean()-1)==saved['relative_gap']
        records.append(dict(training_seed=seed,normal_predictions_restored=1000,train_mean=saved['train_mean'],validation_mean=saved['validation_mean'],relative_gap=saved['relative_gap']))
        del model;torch.cuda.empty_cache()
    result=dict(passed=True,exact_original_and_inner_folds_verified=folds,finite_network_states_verified=weights,
        normal_reconstruction_restored=records,source_sha256=m.sha(__file__),input_protocol_sha256=m.sha(m.OUT/'input_protocol.json'),
        official_test_loaded=False,no_selection_performed=True)
    hw2.write_json(m.OUT/'supplementary_audit.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()

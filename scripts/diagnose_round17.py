"""Post-verification fixed synthetic-domain diagnostics; never select a model."""
from pathlib import Path
import sys,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import draem_v17 as m
import torch,numpy as np
import hw2,optimize_hw2 as v2
def main():
    m.install_test_guard();verified=v2.read(m.OUT/'verification.json');splits=v2.read(hw2.RESULTS/'splits.json')
    results=[]
    for seed in verified['neural_initializations']:
        checkpoint=torch.load(m.OUT/f'seed{seed}/epoch100.pt',map_location='cpu',weights_only=False)
        r,s=m.models(seed);r.load_state_dict(checkpoint['reconstruction']);s.load_state_dict(checkpoint['segmentation']);r.eval();s.eval();del checkpoint
        groups=[];masks=[]
        for name,records in [('gradient_training_normals',splits['train_normal']),('held_validation_normals',splits['validation_normal'])]:
            d=m.NormalDataset(records);samples=[]
            for i in range(64):
                key=17200+i;torch.manual_seed(key);np.random.seed(key);m.ia.seed(key)
                d.rot.seed_(key+1)
                for j,augmenter in enumerate(d.augmenters):augmenter.seed_(key+20+j)
                samples.append(d[i])
            mask=np.stack([b['anomaly_mask'] for b in samples]);masks.append(mask);counts=np.zeros(4,np.int64);mse=[]
            with torch.inference_mode():
                for start in range(0,64,8):
                    batch=samples[start:start+8];clean=torch.from_numpy(np.stack([b['image'] for b in batch])).cuda();aug=torch.from_numpy(np.stack([b['augmented_image'] for b in batch])).cuda()
                    rec=r(aug);p=s(torch.cat([rec,aug],1)).softmax(1)[:,1].cpu().numpy()
                    for j,b in enumerate(batch):counts+=v2.direct_metrics(p[j]>=.5,b['anomaly_mask'][0].astype(bool))
                    mse.extend((rec-clean).square().mean((1,2,3)).cpu().numpy().tolist())
            groups.append(dict(group=name,synthetic_pixel_metrics=hw2.confusion_metrics(*counts),synthetic_reconstruction_mse=float(np.mean(mse)),
                samples=64,normal_source_pool=len(records),mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),fixed_threshold=.5))
        assert np.array_equal(masks[0],masks[1])
        results.append(dict(training_seed=seed,epoch=100,groups=groups,
            synthetic_fit_minus_held_f1=groups[0]['synthetic_pixel_metrics']['f1']-groups[1]['synthetic_pixel_metrics']['f1']))
        del r,s;torch.cuda.empty_cache()
    hw2.write_json(m.OUT/'synthetic_diagnosis.json',dict(passed=True,results=results,source_sha256=m.sha(__file__),
        checkpoint_sha256={f'seed{s}/epoch100.pt':m.sha(m.OUT/f'seed{s}/epoch100.pt') for s in verified['neural_initializations']},
        no_selection_performed=True,no_real_defect_masks_used=True,official_test_loaded=False,
        limitations='Fixed 64 samples on each normal pool, identical synthetic masks and augmentation seeds. Epoch100 and threshold0.5 predetermined. DTD sources overlap augmentation training, so this probes held normal textures, not novel anomaly categories. High synthetic F1 with low real F1 supports a domain/annotation mismatch inference, not a causal proof. Last epoch need not be selected by real inner validation.'))
    print(results,flush=True)
if __name__=='__main__':torch.set_num_threads(4);main()

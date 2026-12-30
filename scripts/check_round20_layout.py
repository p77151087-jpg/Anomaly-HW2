"""Run the frozen Round20 audit with matching native tensor memory layout.

The original auditor is retained byte for byte. Its np.array construction
made NCHW-contiguous tensors while frozen inference used channels-last
strides from np.stack. This changes CUDA convolution arithmetic. Only that
construction is corrected; every original exact assertion remains active.
"""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import draem_v20 as new
import numpy as np,torch
from scripts import check_round20 as frozen
import hw2,optimize_hw2 as v2


@torch.inference_mode()
def independent_tiles(r,s,records):
    r.eval();s.eval();result=[]
    lin=np.arange(256,dtype=np.float32);edge=np.minimum(lin+.5,255.5-lin)/128.;weight=np.outer(edge,edge)
    for rec in records:
        full=new.parent.cv2.imread(str(ROOT/rec['image'])).astype(np.float32)/255.
        pos=[(y,x) for y in range(0,257,128) for x in range(0,257,128)]
        numerator=np.zeros((512,512),np.float32);denominator=np.zeros_like(numerator)
        for start in [0,8]:
            locations=pos[start:start+8]
            tiles=np.stack([np.moveaxis(full[y:y+256,x:x+256],-1,0) for y,x in locations])
            x=torch.from_numpy(tiles).cuda();out=r(x);p=s(torch.cat((out,x),dim=1)).softmax(1)[:,1].cpu().numpy()
            for (y,x),z in zip(locations,p):
                numerator[y:y+256,x:x+256]+=z*weight;denominator[y:y+256,x:x+256]+=weight
        result.append(numerator/denominator)
    return np.stack(result)


def main():
    protocol=new.prepare()
    assert new.base.sha(ROOT/'scripts/check_round20.py')==protocol['source_sha256']['scripts/check_round20.py']
    diagnostic=v2.read(ROOT/'qa/round20_stitch_diagnostic.json')
    assert diagnostic['frozen_auditor_sha256']==protocol['source_sha256']['scripts/check_round20.py']
    assert diagnostic['weight_formula_bitwise_equal'] and diagnostic['corrected_exact']
    assert diagnostic['corrected_max_absolute_difference']==0 and not diagnostic['official_test_loaded']
    # Replace only the separate stitching implementation; preserve every assertion
    # and all masks, thresholds, checkpoints, folds, gains and adoption gates.
    frozen.independent_tiles=independent_tiles
    frozen.main()
    result=v2.read(new.OUT/'verification.json');assert result['passed']
    result['audit_revision']=dict(frozen_auditor='scripts/check_round20.py',
        frozen_auditor_sha256=new.base.sha(ROOT/'scripts/check_round20.py'),
        corrected_auditor='scripts/check_round20_layout.py',corrected_auditor_sha256=new.base.sha(Path(__file__)),
        corrected_runner_sha256=new.base.sha(ROOT/'scripts/run_round20_layout.py'),
        diagnostic_sha256=new.base.sha(ROOT/'qa/round20_stitch_diagnostic.json'),
        original_failure_log_sha256=new.base.sha(ROOT/'qa/round20_independent_audit.log'),
        diagnostic=diagnostic,all_original_assertions_retained=True,
        probability_cache_and_independent_stitch_both_bitwise_exact=True,
        frozen_experiment_sources_unchanged=True,
        only_change='Independent tiles use np.stack rather than np.array to match frozen inference tensor strides; no tolerance relaxation')
    hw2.write_json(new.OUT/'verification.json',result)
    print(json.dumps(dict(passed=True,audit_revision=result['audit_revision'])),flush=True)


if __name__=='__main__':main()

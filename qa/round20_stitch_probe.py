"""Diagnose the independent auditor input layout without changing frozen sources."""
from pathlib import Path
import sys, ast, copy, hashlib, json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import draem_v20 as new
import numpy as np, torch
from scripts import check_round20 as original
import hw2,optimize_hw2 as v2

def main():
    new.base.install_test_guard();torch.set_num_threads(4);new.parent.cv2.setNumThreads(1);new.prepare()
    checkpoint=new.directory('patch_dtd',42)/'epoch10.pt'
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False);r,s=new.base.models(42)
    r.load_state_dict(ck['reconstruction']);s.load_state_dict(ck['segmentation']);del ck
    records=v2.read(hw2.RESULTS/'splits.json')['validation_normal'][:3]
    expected,_=new.probabilities(r,s,records,'patch_dtd')
    previous=original.independent_tiles(r,s,records)
    tree=ast.parse((ROOT/'scripts/check_round20.py').read_text(encoding='utf-8'))
    function=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='independent_tiles'))
    targets=[n for n in ast.walk(function) if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='tiles' for x in n.targets)]
    assert len(targets)==1 and ast.unparse(targets[0].value.func)=='np.array'
    targets[0].value.func.attr='stack'
    namespace=dict(original.__dict__);exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),'<layout-only diagnostic>','exec'),namespace)
    corrected=namespace['independent_tiles'](r,s,records)
    full=new.parent.cv2.imread(str(ROOT/records[0]['image'])).astype(np.float32)/255.
    tiles=[np.moveaxis(full[y:y+256,x:x+256],-1,0) for y in (0,128,256) for x in (0,128,256)][:8]
    lin=np.arange(256,dtype=np.float32);edge=np.minimum(lin+.5,255.5-lin)/128.;weight=np.outer(edge,edge)
    report=dict(frozen_auditor_sha256=new.base.sha(ROOT/'scripts/check_round20.py'),checkpoint_sha256=new.base.sha(checkpoint),
        sample_images=[x['image'] for x in records],original_exact=bool(np.array_equal(expected,previous)),
        original_max_absolute_difference=float(np.abs(expected-previous).max()),original_different_values=int(np.count_nonzero(expected!=previous)),
        weight_formula_bitwise_equal=bool(np.array_equal(weight,new.tile_weight())),
        array_strides=list(np.array(tiles).strides),stack_strides=list(np.stack(tiles).strides),
        array_torch_stride=list(torch.from_numpy(np.array(tiles)).stride()),stack_torch_stride=list(torch.from_numpy(np.stack(tiles)).stride()),
        corrected_exact=bool(np.array_equal(expected,corrected)),corrected_max_absolute_difference=float(np.abs(expected-corrected).max()),
        only_change='Independent auditor np.array(tiles) to np.stack(tiles) to match the frozen inference memory layout; weights, training, thresholds and folds unchanged',
        official_test_loaded=False)
    assert report['weight_formula_bitwise_equal'] and report['corrected_exact']
    hw2.write_json(ROOT/'qa/round20_stitch_diagnostic.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()

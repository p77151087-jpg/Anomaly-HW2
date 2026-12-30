"""Analytical CW-SSIM checks before any candidate F1 is observed."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import cwssim_v23 as new

def main():
    new.guard();rng=np.random.default_rng(23)
    a=rng.normal(size=(21,23))+1j*rng.normal(size=(21,23));b=rng.normal(size=a.shape)+1j*rng.normal(size=a.shape)
    actual=new.local_cw(a,b);naive=[]
    for y,x in [(3,3),(8,10),(17,19)]:
        aa=a[y-3:y+4,x-3:x+4];bb=b[y-3:y+4,x-3:x+4]
        expected=1.-(2*abs(np.sum(aa*np.conj(bb)))+.001)/(np.sum(abs(aa)**2+abs(bb)**2)+.001)
        assert abs(expected-actual[y,x])<1e-12;naive.append(float(expected))
    assert np.max(new.local_cw(a,a))<1e-12
    assert np.max(new.local_cw(a,a*np.exp(1.2j)))<1e-12
    assert np.allclose(new.local_cw(a,b),new.local_cw(b,a),atol=1e-12)
    assert np.count_nonzero(new.local_cw(np.zeros_like(a),np.zeros_like(a)))==0
    for value in (0,1):
        model=new.ConstantFilter(value);assert np.array_equal(model.predict_proba([[],[]]),np.tile([1-value,value],(2,1)))
        assert np.array_equal(new.restore_models([None,dict(kind='constant_filter',value=value),None])[1].predict_proba([[]]),[[1-value,value]])
    y,x=np.mgrid[:512,:512];image=(.5+.1*np.sin(x/3.)+.1*np.cos(y/5.)).astype(np.float32)
    t=time.time();same=new.cw_map(image,[np.zeros_like(image)]);assert same.shape==(512,512) and np.max(same)<1e-6
    residual=np.zeros_like(image);residual[200:220,230:280]=.2
    changed=new.cw_map(image,[residual]);assert np.isfinite(changed).all() and changed.min()>=0 and changed.max()<=1
    near=float(changed[195:225,225:285].mean());far=float(changed[50:100,50:100].mean());assert near>far+.005
    for n in new.SOURCES:assert (new.ROOT/n).exists(),n
    new.hw2.write_json(new.OUT/'preflight.json',dict(passed=True,naive_local_windows=naive,identity_max=float(same.max()),phase_invariance=True,symmetry=True,zero_energy_finite=True,localized_defect_near=near,localized_defect_far=far,seconds=time.time()-t,pyrtools_version=new.pyrtools.__version__,official_test_loaded=False))
    print(dict(preflight=True,near=near,far=far),flush=True)

if __name__=='__main__':
    new.OUT.mkdir(parents=True,exist_ok=True);main()

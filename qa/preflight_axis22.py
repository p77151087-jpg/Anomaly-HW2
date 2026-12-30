"""Fail before fitting if input features, bounds or Test guard are invalid."""
from pathlib import Path
import sys,ast
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import axis_v22 as new
import numpy as np
from threadpoolctl import threadpool_limits

def main():
    new.install_guard()
    for name in new.SOURCES:ast.parse((ROOT/name).read_text(encoding='utf-8'))
    p=new.prepare();entries,truth,arrays=new.previous.load()
    assert len(entries)==350 and sum(e['defective'] for e in entries)==150
    assert truth.shape==(350,512,512) and len(new.CONFIGS)==7
    with threadpool_limits(2):
        teacher=new.multi.fit(entries,np.arange(280),p['geometry_config'])
        shapes=new.diag.shapes({'components':entries[200]['components']},teacher,p['geometry_config']);assert shapes
        x=new.profile(arrays,200,shapes[0]);assert x.shape==(39,) and np.isfinite(x).all()
        synthetic_x=np.random.default_rng(42).normal(size=(80,39));synthetic_y=np.zeros((80,2))
        for c in new.CONFIGS[1:]:assert new.fit_corrector(synthetic_x,synthetic_y,c).predict(x[None]).shape==(1,2)
    try:
        with open(ROOT/'data/Class8/Test/1.png','rb'):pass
    except RuntimeError as e:assert 'Round22 excludes' in str(e)
    else:raise AssertionError('Test guard ineffective')
    new.hw2.write_json(new.OUT/'preflight.json',dict(passed=True,feature_count=39,candidates=7,test_guard_verified=True,input_protocol_sha256=new.sha(new.OUT/'input_protocol.json')))
    print('Round22 preflight passed: 39 features, seven frozen candidates, Test access blocked.',flush=True)

if __name__=='__main__':main()

"""Overlap disjoint seed42 CPU validation with seed123 GPU training."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import gradient_v32 as new
from threadpoolctl import threadpool_limits
new.guard()
deadline=time.monotonic()+600
while not (new.directory(2,42)/'residual_cache.json').exists():
    assert time.monotonic()<deadline
    time.sleep(5)
with threadpool_limits(2):
    new.extract(42)
    for fs in new.FOLDS:new.validate(42,fs)

"""Reproduce Round20 with the documented memory-layout auditor correction."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    for script,args in [('qa/preflight_draem20.py',[]),('draem_v20.py',['run']),('qa/round20_stitch_probe.py',[]),('scripts/check_round20_layout.py',[])]:
        subprocess.run([sys.executable,str(ROOT/script),*args],check=True,cwd=ROOT)

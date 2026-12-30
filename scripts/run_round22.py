"""Reproduce the frozen Round22 protocol and independent audit."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for script,args in [('qa/preflight_axis22.py',[]),('axis_v22.py',['run']),('scripts/check_round22.py',[])]:
    subprocess.run([sys.executable,str(ROOT/script),*args],cwd=ROOT,check=True)

"""Reproduce fixed-weight CW-SSIM experiment and independent verification."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for script,args in [('qa/preflight_cwssim23.py',[]),('cwssim_v23.py',['run']),('scripts/check_round23.py',[])]:
    subprocess.run([sys.executable,str(ROOT/script),*args],cwd=ROOT,check=True)

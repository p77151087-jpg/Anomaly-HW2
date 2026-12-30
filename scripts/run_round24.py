"""Run preflight, two matched SSIM AEs and complete independent nested verification."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for script,args in [('qa/preflight_ssim24.py',[]),('ssim_v24.py',['run']),('scripts/check_round24.py',[])]:
    subprocess.run([sys.executable,str(ROOT/script),*args],cwd=ROOT,check=True)

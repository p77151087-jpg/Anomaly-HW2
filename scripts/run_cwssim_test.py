"""Run the explicitly authorized Test benchmark after a separate Train freeze."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for script,args in [('cwssim_test.py',['freeze']),('cwssim_test.py',['evaluate']),('scripts/check_cwssim_test.py',[])]:
    subprocess.run([sys.executable,str(ROOT/script),*args],cwd=ROOT,check=True)

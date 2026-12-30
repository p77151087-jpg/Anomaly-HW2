"""Run frozen four-arm DRAEM ablation, then restore and verify all results."""
from pathlib import Path
import sys,subprocess
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    subprocess.run([sys.executable,str(ROOT/'draem_v18.py'),'run'],check=True,cwd=ROOT)
    subprocess.run([sys.executable,str(ROOT/'scripts/check_round18.py')],check=True,cwd=ROOT)

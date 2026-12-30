"""Run the locked DRAEM adaptation and independently verify its results."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    subprocess.run([sys.executable,str(ROOT/'draem_v17.py'),'run'],check=True,cwd=ROOT)
    subprocess.run([sys.executable,str(ROOT/'scripts/check_round17.py')],check=True,cwd=ROOT)

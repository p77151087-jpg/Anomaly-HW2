"""Train fitting-only width calibrators and audit all held predictions."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    subprocess.run([sys.executable,str(ROOT/'width_v21.py'),'run'],check=True,cwd=ROOT)
    subprocess.run([sys.executable,str(ROOT/'scripts/check_round21.py')],check=True,cwd=ROOT)

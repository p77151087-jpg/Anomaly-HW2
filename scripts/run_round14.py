"""Reproduce the two dense U-Net input ablations and independent audit."""
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    for command in [['unet_v14.py','run'],['scripts/check_round14.py']]:
        subprocess.run([sys.executable,*command],cwd=ROOT,check=True)

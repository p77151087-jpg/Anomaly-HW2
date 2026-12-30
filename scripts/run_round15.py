"""Reproduce U-Net inference and full-image training optimizations."""
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    for command in [['unet_opt_v15.py','run'],['scripts/check_round15.py']]:
        subprocess.run([sys.executable,*command],cwd=ROOT,check=True)

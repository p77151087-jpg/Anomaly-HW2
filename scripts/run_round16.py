"""Reproduce frozen U-Net ellipse projection and its independent restoration audit."""
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    for command in [['unet_ellipse_v16.py','run'],['scripts/check_round16.py']]:
        subprocess.run([sys.executable,*command],cwd=ROOT,check=True)

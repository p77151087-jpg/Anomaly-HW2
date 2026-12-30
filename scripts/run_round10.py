"""Reproduce input-distribution alignment after the round-nine input bank exists."""
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
commands=[['aligned_synthetic_v10.py','prepare'],['aligned_transfer_v10.py','--variant','all','--seed','20261006'],
          ['aligned_transfer_v10.py','--variant','all','--seed','20261016'],['scripts/check_round10.py']]

if __name__=='__main__':
    for command in commands:subprocess.run([sys.executable,*command],cwd=ROOT,check=True)

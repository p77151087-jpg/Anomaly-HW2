"""Reproduce weak-target alignment without evaluating official Test again."""
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
commands=[['weak_replay_v9.py'],['weak_transfer_v9.py','--variant','all','--seed','20261006'],
          ['weak_transfer_v9.py','--variant','all','--seed','20261016'],['scripts/check_round9.py']]

if __name__=='__main__':
    for command in commands:subprocess.run([sys.executable,*command],cwd=ROOT,check=True)

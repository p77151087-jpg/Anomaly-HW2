"""Reproduce synthetic pretraining and both matched real Train fold runs."""
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
commands=[['synthetic_v8.py','prepare'],['synthetic_v8.py','train'],
          ['transfer_v8.py','--variant','all','--seed','20261006'],
          ['transfer_v8.py','--variant','all','--seed','20261016'],['scripts/check_round8.py']]

if __name__=='__main__':
    for command in commands:subprocess.run([sys.executable,*command],cwd=ROOT,check=True)

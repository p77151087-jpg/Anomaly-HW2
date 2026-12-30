"""Reproduce learning diagnostics and controlled Train-only adjustments."""
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
commands=[['diagnose_v7.py'],['refine_v7.py','prepare'],
          ['refine_v7.py','validate','--size','96','--output','width96'],
          ['refine_v7.py','validate','--size','192','--output','width192'],
          ['refine_v7.py','validate','--size','256','--output','width256'],
          ['refine_v7.py','validate','--size','256','--mode','width_angle','--output','width_angle256'],
          ['augmentation_v7.py'],
          ['refine_v7.py','validate','--size','192','--seed','20261016','--output','width192_repeat'],
          ['scripts/check_round7.py']]

if __name__=='__main__':
    for command in commands:subprocess.run([sys.executable,*command],cwd=ROOT,check=True)

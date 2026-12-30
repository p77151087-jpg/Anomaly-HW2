"""Reproduce supervised geometry experiments; never evaluate official Test."""
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]

commands=[['roi_hw2.py','prepare'],
          ['roi_hw2.py','validate','--mode','cnn','--loss','dice','--output','cnn_dice'],
          ['roi_hw2.py','validate','--mode','mlp','--loss','dice','--output','mlp_dice'],
          ['roi_hw2.py','validate','--mode','cnn','--loss','parameter','--output','cnn_parameter'],
          ['overlap_hw2.py','--output','dice'],
          ['overlap_hw2.py','--seed','20261016','--output','dice_repeat'],
          ['roi_residual_hw2.py','--output','bounded_cnn'],
          ['patchkernel_hw2.py','prepare'],['patchkernel_hw2.py','probe'],
          ['scripts/check_round6.py']]

if __name__=='__main__':
    for command in commands:subprocess.run([sys.executable,*command],cwd=ROOT,check=True)

"""Reproduce the frozen inference augmentation comparison and verification."""
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    for command in [['tta_v13.py', 'prepare'], ['tta_v13.py', 'run'], ['scripts/check_round13.py']]:
        subprocess.run([sys.executable, *command], cwd=ROOT, check=True)

"""Separate preflight, fixed experiment and independent verification processes."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for args in [['qa/preflight_fourier25.py'],['fourier_v25.py','run'],['scripts/check_round25.py']]:
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)

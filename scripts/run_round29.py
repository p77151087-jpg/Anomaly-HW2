"""Run preregistered robust-geometry preflight, fitting and independent verification."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for args in [['qa/preflight_robust29.py'],['robust_geometry_v29.py','run'],['scripts/check_round29.py']]:
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)

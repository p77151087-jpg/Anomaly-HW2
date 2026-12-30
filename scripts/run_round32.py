"""Run fixed gradient-loss preflight, four new trainings and independent audit."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for args in [['qa/preflight_gradient32.py'],['gradient_v32.py','run'],['scripts/check_round32.py']]:
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)

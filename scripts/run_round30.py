"""Run fixed Contractive AE preflight, six trainings and independent audit."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for args in [['qa/preflight_contractive30.py'],['contractive_v30.py','run'],['scripts/check_round30.py']]:
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)

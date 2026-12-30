"""Run fixed VAE preflight, six trainings and independent audit."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for args in [['qa/preflight_vae31.py'],['vae_v31.py','run'],['scripts/check_round31.py']]:
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)

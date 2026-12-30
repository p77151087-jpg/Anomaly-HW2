"""Run the fixed inpainting preflight, normal training and independent audit."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for args in [['qa/preflight_inpaint28.py'],['inpaint_v28.py','run'],['scripts/check_round28.py']]:
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)

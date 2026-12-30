"""Run the frozen Round27 preflight, normal memory experiment and independent audit."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for args in [['qa/preflight_patch27.py'],['patch_memory_v27.py','run'],['scripts/check_round27.py']]:
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)

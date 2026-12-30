from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for args in [['qa/preflight_feature26.py'],['feature_ae_v26.py','run'],['scripts/check_round26.py']]:
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)

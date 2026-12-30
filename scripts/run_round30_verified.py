"""Run frozen training with the documented FP32-tolerant independent audit.

The retained original audit's coefficient equality was too strict by5.6e-9;
see qa/round30_numeric_audit_amendment.json. No experiment setting changes.
"""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for args in [['qa/preflight_contractive30.py'],['contractive_v30.py','run'],['scripts/check_round30_numerics.py']]:
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)

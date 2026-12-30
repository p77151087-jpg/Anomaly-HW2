"""Run the frozen grayscale intervention and independently restore results."""
from pathlib import Path
import sys, subprocess
ROOT = Path(__file__).resolve().parents[1]
if __name__=='__main__':
    subprocess.run([sys.executable, str(ROOT/'qa/preflight_draem19.py')], check=True, cwd=ROOT)
    subprocess.run([sys.executable, str(ROOT/'draem_v19.py'), 'run'], check=True, cwd=ROOT)
    subprocess.run([sys.executable, str(ROOT/'scripts/check_round19.py')], check=True, cwd=ROOT)

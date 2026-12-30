"""Reproduce the fixed normal-only AE dropout experiment, then verify it."""
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
COMMANDS = [['ae_dropout_v12.py', 'prepare'],
            ['ae_dropout_v12.py', 'run', '--seed', '42'],
            ['ae_dropout_v12.py', 'run', '--seed', '123'],
            ['scripts/check_round12.py']]
if __name__ == '__main__':
    for command in COMMANDS:
        subprocess.run([sys.executable, *command], cwd=ROOT, check=True)

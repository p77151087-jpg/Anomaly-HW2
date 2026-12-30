"""Run the fixed dropout comparison after verified round-nine encoders exist."""
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
COMMANDS = [['dropout_v11.py', 'prepare'],
            ['dropout_v11.py', 'validate', '--seed', '20261006'],
            ['dropout_v11.py', 'validate', '--seed', '20261016'],
            ['scripts/check_round11.py']]

if __name__ == '__main__':
    for command in COMMANDS:
        subprocess.run([sys.executable, *command], cwd=ROOT, check=True)

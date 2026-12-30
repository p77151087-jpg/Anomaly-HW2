"""Replay fourth-round validation stages and preserve existing Test evidence."""
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    run('multiscale_hw2.py', 'prepare')
    run('multiscale_hw2.py', 'polarity')
    stages = [('multiscale_pose', 'nested_multiscale_pose.json'), ('axes', 'nested_axes.json'),
              ('ratios', 'nested_ratios.json'), ('regularization', 'nested_cv.json')]
    for stage, filename in stages:
        run('multiscale_hw2.py', 'validate', '--stage', stage, '--output-file', filename)
    run('multiscale_hw2.py', 'validate', '--fold-seed', '20261016', '--output-file', 'nested_repeat.json')
    run('extraction_hw2.py', 'prepare')
    run('extraction_hw2.py', 'validate')
    run('round4_hw2.py', 'freeze')
    run('scripts/check_round4.py')
    run('round4_hw2.py', 'evaluate')
    run('scripts/make_round4_figures.py')


if __name__ == '__main__':
    main()

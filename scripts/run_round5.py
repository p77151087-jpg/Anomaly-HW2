"""Reproduce bottleneck analysis without another official Test evaluation."""
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    commands=[['bottleneck_hw2.py','diagnose'],['bottleneck_hw2.py','probe'],['bottleneck_hw2.py','learning'],
              ['signedcurve_hw2.py','prepare'],['signedcurve_hw2.py','probe'],
              ['signedcurve_hw2.py','validate'],
              ['signedcurve_hw2.py','validate','--seed','20261016','--output-file','nested_repeat.json'],
              ['scripts/probe_weighting_v5.py'],['scripts/summarize_bottleneck_v5.py']]
    for command in commands:
        subprocess.run([sys.executable,*command],cwd=ROOT,check=True)


if __name__=='__main__':main()

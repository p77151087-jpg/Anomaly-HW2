"""Reproduce third-round validation, freeze once, then evaluate once.

Run earlier notebook stages first to prepare splits, E7, and validation caches.
Use a fresh output directory for a genuine rerun; packaged results are evidence.
"""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(*arguments):
    subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT, check=True)


def main():
    run('scripts/audit_round3.py')
    for seed in (42, 123):
        for command in ('train', 'cache'):
            run('denoise_hw2.py', command, '--seed', seed)
    run('ensemble_hw2.py')
    candidates = [
        ('geometry_pose_original', 'signed', 5, 30, 2, False, False),
        ('denoise_geometry42_high', 'denoise_seed42', 3, 30, 2, False, True),
        ('denoise_geometry123_high', 'denoise_seed123', 3, 30, 2, False, True),
        ('denoise_pose42', 'denoise_seed42', 3, 30, 2, False, False),
        ('geometry_trees_original', 'signed', 5, 30, 2, True, False),
        ('denoise_trees42', 'denoise_seed42', 3, 30, 2, True, False),
        ('ensemble_geometry', 'ensemble', 3, 12, 1.5, False, False),
    ]
    for name, residual, window, area, elongation, trees, six_features in candidates:
        target = ROOT / 'results' / name
        if (target / 'nested_cv.json').exists():
            result = json.loads((target / 'nested_cv.json').read_text(encoding='utf-8'))
            if len(result['folds']) == 5:
                print('Retaining completed evidence:', name, flush=True)
                continue
        arguments = ['--output', name, '--residual', residual, '--threshold', '.06', '--window', window,
                     '--min-area', area, '--min-elongation', elongation]
        if trees:
            arguments += ['--trees']
        for command in ('prepare', 'enrich'):
            run('geometry_hw2.py', command, *arguments)
        if six_features:
            # Earlier high-threshold candidates preceded the pose-feature extension.
            path = target / 'validation_components.json'
            records = json.loads(path.read_text(encoding='utf-8'))
            for record in records:
                for component in record['components']:
                    component['curve_features'] = component['curve_features'][:6]
            path.write_text(json.dumps(records, indent=2), encoding='utf-8')
        run('geometry_hw2.py', 'nested', *arguments)
    run('scripts/check_round3.py')
    run('round3_hw2.py', 'freeze')
    run('round3_hw2.py', 'evaluate')
    run('scripts/make_round3_figures.py')


if __name__ == '__main__':
    main()

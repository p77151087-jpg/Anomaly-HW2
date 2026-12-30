"""Validation-only sensitivity to fragmented residual components."""
import argparse
import json
import numpy as np
from sklearn.model_selection import StratifiedKFold
import hw2
import optimize_hw2 as v2
import geometry_hw2 as geom
import multiscale_hw2 as multi

VARIANTS = [('threshold045', .045, 3), ('threshold075', .075, 3), ('closing5', .06, 5)]


def prepare():
    base = v2.read(multi.OUT / 'validation_components.json')
    maps = [np.load(v2.CACHE/name, mmap_mode='r') for name in ('ensemble.npy', 'denoise_seed42.npy', 'denoise_seed123.npy')]
    for name, threshold, closing in VARIANTS:
        target = multi.OUT / f'components_{name}.json'
        if target.exists():
            continue
        entries = []
        for i, old in enumerate(base):
            score = v2.score_map(maps[0][i], 'squared', 3, 8)
            signed = (maps[1][i]+maps[2][i])/2
            components = v2.extract_components(score, threshold, closing=closing)
            for c in components:
                c['curve_features'] = geom.curve_features(score, c)
                c['multiscale'] = multi.feature_block(score, c)
                c['polarity'] = multi.polarity_features(signed, c)
            entry = {'image': old['image'], 'defective': old['defective'],
                     'components': [{k: value.tolist() if isinstance(value, np.ndarray) else value for k, value in c.items()} for c in components]}
            if 'label_geometry' in old:
                entry['label_geometry'] = old['label_geometry']
                if components:
                    entry['diagnostic_nearest_component'] = int(np.argmin([np.linalg.norm(c['center']-np.array(old['label_geometry']['center'])) for c in components]))
            entries.append(entry)
        hw2.write_json(target, entries)
        print('Prepared extraction variant', name, flush=True)


def validate():
    truth = np.load(v2.CACHE / 'truth.npy', mmap_mode='r')
    rows = []
    config = {'form': 'ratio_kernel', 'alpha': .01, 'gamma_factor': .25, 'axis_only': True, 'pose_correction': True, 'filter': True}
    for name in ['baseline', *[row[0] for row in VARIANTS]]:
        entries = v2.read(multi.OUT / ('validation_components.json' if name == 'baseline' else f'components_{name}.json'))
        pooled, reports = np.zeros(4, np.int64), []
        for training, validation in StratifiedKFold(5, shuffle=True, random_state=20261006).split(entries, [e['defective'] for e in entries]):
            models = multi.fit(entries, training, config)
            fit = multi.metrics(entries, truth, training, models, config)
            held = multi.metrics(entries, truth, validation, models, config)
            pooled += held
            reports.append({'fitting': hw2.confusion_metrics(*fit), 'held_out': hw2.confusion_metrics(*held)})
        row = {'extraction': name, 'config': config, 'out_of_fold': hw2.confusion_metrics(*pooled), 'folds': reports}
        rows.append(row)
        hw2.write_json(multi.OUT / 'extraction_sensitivity.json', rows)
        print(json.dumps({'extraction': name, 'oof_f1': row['out_of_fold']['f1']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'validate'])
    args = parser.parse_args()
    {'prepare': prepare, 'validate': validate}[args.command]()

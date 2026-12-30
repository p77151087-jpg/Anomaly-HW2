"""Round 5: validation-only attribution and controlled geometry experiments.

Oracle substitutions are label-assisted diagnostics, never deployable predictions.
All learned parameters use fitting-fold labels only. No official Test is loaded.
"""
from __future__ import annotations
import argparse
import json
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
import hw2
import optimize_hw2 as v2
import geometry_hw2 as geom
import multiscale_hw2 as multi

OUT = hw2.RESULTS / 'bottleneck_v5'
BASE = dict(form='ratio_kernel', alpha=.01, gamma_factor=.25, axis_only=True,
            pose_correction=True, filter=True)


def load():
    hw2.seed_everything()
    return (v2.read(multi.OUT / 'validation_components.json'),
            np.load(v2.CACHE / 'truth.npy', mmap_mode='r'))


def shapes(entry, models, config):
    regressor, classifier, pose = models
    result = []
    for j, c in enumerate(entry['components']):
        if not multi.eligible(c):
            continue
        if classifier is not None and classifier.predict_proba([multi.inputs(c, 'shape')])[0, 1] < .5:
            continue
        value = regressor.predict([multi.inputs(c, config['form'])])[0]
        if config['form'].startswith('ratio'):
            value = value * max(c['axes'][1], 1.)
        if pose is not None:
            value = np.r_[value[:2], pose.predict([geom.features(c, 'pose')])[0][2:]]
        copy = {k: np.asarray(v) if k in ('center', 'vectors', 'axes') else v for k, v in c.items()}
        copy['raw_axes'] = value[:2].copy()
        copy['axes'] = np.clip(value[:2], config.get('lower_axes', [2, 4]), config.get('upper_axes', [50, 120]))
        copy['component_index'] = j
        if len(value) > 2:
            copy['center'] = copy['center'] + np.clip(value[2:4], -10, 10) @ copy['vectors'].T
            a = np.clip(value[4], -.4, .4)
            copy['vectors'] = copy['vectors'] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        result.append(copy)
    return result


def render(components):
    return v2.ellipse_prediction(components, multi.MIN_AREA, 0, 0, multi.MIN_ELONGATION)


def diagnose():
    entries, truth = load()
    report = v2.read(multi.OUT / 'nested_cv.json')
    keys = ['baseline', 'oracle_short_axis', 'oracle_long_axis', 'oracle_axes',
            'oracle_center', 'oracle_orientation', 'oracle_all_geometry', 'oracle_detection']
    totals = {key: np.zeros(4, np.int64) for key in keys}
    records = []
    clipping = []
    for fold in report['folds']:
        config = fold['selected']
        models = multi.fit(entries, fold['fitting_indices'], config)
        for i in fold['held_out_indices']:
            e = entries[i]
            predicted = shapes(e, models, config)
            baseline = render(predicted)
            assert np.array_equal(baseline, multi.predict({'components': e['components']}, models, config))
            values = v2.direct_metrics(baseline, truth[i])
            totals['baseline'] += values
            matched = e.get('diagnostic_nearest_component')
            good = matched is not None and np.linalg.norm(np.array(e['components'][matched]['center'])-e['label_geometry']['center']) <= 10
            kept = next((p for p in predicted if p['component_index'] == matched), None) if good else None
            record = {'index': i, 'image': e['image'], 'defective': e['defective'], 'fold': fold['fold'],
                      'counts': values.tolist(), 'f1': hw2.confusion_metrics(*values)['f1'],
                      'matched_and_kept': kept is not None}
            if kept is not None:
                record.update(label_axes=e['label_geometry']['axes'], predicted_axes=kept['axes'].tolist(),
                              raw_axes=kept['raw_axes'].tolist(),
                              center_error=float(np.linalg.norm(kept['center']-e['label_geometry']['center'])))
                clipping.append(np.any(kept['raw_axes'] != kept['axes']))
            records.append(record)
            for key in keys[1:]:
                changed = [p.copy() for p in predicted]
                if key == 'oracle_detection':
                    changed = [p for p in changed if good and p['component_index'] == matched]
                    # Detection diagnostic removes extra detections and fills only missed labels.
                    if e['defective'] and not changed:
                        changed = [{**e['label_geometry'], 'area': 100, 'elongation': 2}]
                elif kept is not None:
                    p = next(p for p in changed if p['component_index'] == matched)
                    label = e['label_geometry']
                    if key == 'oracle_short_axis':
                        p['axes'] = np.array([label['axes'][0], p['axes'][1]])
                    elif key == 'oracle_long_axis':
                        p['axes'] = np.array([p['axes'][0], label['axes'][1]])
                    else:
                        for field in {'oracle_axes': ['axes'], 'oracle_center': ['center'],
                                      'oracle_orientation': ['vectors'], 'oracle_all_geometry': ['axes','center','vectors']}[key]:
                            p[field] = np.asarray(label[field])
                # Diagnostic-only label components may be lists.
                for p in changed:
                    for field in ('axes', 'center', 'vectors'):
                        p[field] = np.asarray(p[field])
                totals[key] += v2.direct_metrics(render(changed), truth[i])
        print('Attribution fold', fold['fold'], flush=True)
    records.sort(key=lambda r: r['index'])
    errors = sorted(records, key=lambda r: r['counts'][1]+r['counts'][2], reverse=True)
    total_error = sum(r['counts'][1]+r['counts'][2] for r in records)
    gt_axes = np.asarray([e['label_geometry']['axes'] for e in entries if e['defective']])
    result = {'validation_only': True, 'official_test_loaded': False,
              'oracle_warning': 'ORACLE: held-out ground truth is substituted ONLY to attribute error. These numbers are NOT achieved performance or proven upper bounds.',
              'cases': {k: hw2.confusion_metrics(*v) for k,v in totals.items()},
              'clipped_matched_predictions': int(sum(clipping)), 'matched_predictions': len(clipping),
              'gt_short_below_2': int((gt_axes[:,0] < 2).sum()),
              'gt_short_above_50': int((gt_axes[:,0] > 50).sum()),
              'normal_false_positive_pixels': sum(r['counts'][1] for r in records if not r['defective']),
              'total_error_pixels': total_error,
              'top10_error_fraction': sum(r['counts'][1]+r['counts'][2] for r in errors[:10])/total_error,
              'top20_error_fraction': sum(r['counts'][1]+r['counts'][2] for r in errors[:20])/total_error,
              'per_image': records, 'largest_errors': errors[:20]}
    hw2.write_json(OUT/'attribution.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_image','largest_errors')}), flush=True)


class ResidualKernel:
    """Fitting-only target centering or linear trend, followed by RBF residuals."""
    def __init__(self, mode, alpha, gamma):
        self.mode, self.alpha, self.gamma = mode, alpha, gamma

    def fit(self, x, y):
        self.scaler = StandardScaler().fit(x)
        z, y = self.scaler.transform(x), np.asarray(y)
        self.trend = Ridge(alpha=10.).fit(z, y) if self.mode == 'linear' else y.mean(axis=0)
        baseline = self.trend.predict(z) if self.mode == 'linear' else self.trend
        self.kernel = KernelRidge(alpha=self.alpha, gamma=self.gamma, kernel='rbf').fit(z, y-baseline)
        return self

    def predict(self, x):
        z = self.scaler.transform(x)
        baseline = self.trend.predict(z) if self.mode == 'linear' else self.trend
        return baseline + self.kernel.predict(z)


def fit(entries, indices, config):
    models = list(multi.fit(entries, indices, config))
    if config.get('trend'):
        x, y = [], []
        for i in indices:
            e = entries[i]
            j = e.get('diagnostic_nearest_component')
            if j is None:
                continue
            c = e['components'][j]
            if np.linalg.norm(np.asarray(c['center'])-e['label_geometry']['center']) > 10:
                continue
            x.append(multi.inputs(c, config['form']))
            y.append(np.asarray(e['label_geometry']['axes'])/max(c['axes'][1],1.))
        models[0] = ResidualKernel(config['trend'], config['alpha'], config['gamma_factor']/len(x[0])).fit(x,y)
    return tuple(models)


def metrics(entries, truth, indices, models, config):
    total = np.zeros(4, np.int64)
    for i in indices:
        total += v2.direct_metrics(render(shapes(entries[i], models, config)), truth[i])
    return total


def probe():
    entries, truth = load()
    labels = np.array([e['defective'] for e in entries])
    folds = list(StratifiedKFold(5, shuffle=True, random_state=20261006).split(entries, labels))
    configs = [BASE]
    configs += [{**BASE, 'trend': trend, 'alpha': a} for trend in ('mean','linear') for a in (.001,.01,.1)]
    configs += [{**BASE, 'lower_axes': [1,4], 'upper_axes': [80,120]}]
    rows = []
    for config in configs:
        held, trained, fold_rows = np.zeros(4,np.int64), np.zeros(4,np.int64), []
        for train, val in folds:
            model = fit(entries, train, config)
            hc, tc = metrics(entries,truth,val,model,config), metrics(entries,truth,train,model,config)
            held += hc; trained += tc
            fold_rows.append({'fitting':hw2.confusion_metrics(*tc), 'held_out':hw2.confusion_metrics(*hc)})
        row = {'config': config, 'out_of_fold': hw2.confusion_metrics(*held),
               'fitting': hw2.confusion_metrics(*trained), 'folds': fold_rows}
        rows.append(row)
        hw2.write_json(OUT/'trend_probe.json', {'exploratory_not_nested':True,'official_test_loaded':False,'rows':rows})
        print(json.dumps({'config':config,'held':row['out_of_fold']['f1'],'fit':row['fitting']['f1']}),flush=True)


def learning():
    entries, truth = load()
    labels = np.array([e['defective'] for e in entries])
    folds = list(StratifiedKFold(5, shuffle=True, random_state=20261006).split(entries, labels))
    rows=[]
    for n in (30,60,90,120):
        for repeat in range(3):
            held, trained = np.zeros(4,np.int64),np.zeros(4,np.int64)
            for k,(train,val) in enumerate(folds):
                rng=np.random.default_rng(9183+repeat*100+k)
                normal=train[labels[train]==0]
                positive=rng.permutation(train[labels[train]==1])[:n]
                indices=np.r_[normal,positive]
                model=fit(entries,indices,BASE)
                held+=metrics(entries,truth,val,model,BASE)
                trained+=metrics(entries,truth,indices,model,BASE)
            row={'defects_per_fitting_fold':n,'repeat':repeat,'held_out':hw2.confusion_metrics(*held),'fitting':hw2.confusion_metrics(*trained)}
            rows.append(row)
            hw2.write_json(OUT/'learning_curve.json',{'config':BASE,'official_test_loaded':False,'rows':rows})
            print(json.dumps({'n':n,'repeat':repeat,'held':row['held_out']['f1'],'fit':row['fitting']['f1']}),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['diagnose','probe','learning'])
    args=p.parse_args()
    {'diagnose':diagnose,'probe':probe,'learning':learning}[args.command]()

"""Train-only multiscale residual geometry and regularized component filtering.

Neural weights remain fixed. Regression and optional logistic filtering use real
Train weak labels; this is a supervised postprocessing extension, not normal-only.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import StratifiedKFold
import hw2
import optimize_hw2 as v2
import geometry_hw2 as geom

OUT = hw2.RESULTS / 'multiscale_v4'
MIN_AREA, MIN_ELONGATION = 12, 1.5
LEVELS = (.025, .04, .06, .09)
STAGE = 'regularization'


def feature_block(score, component):
    """Local connected support at four fixed levels; receives no labels or paths."""
    center, vectors = np.asarray(component['center']), np.asarray(component['vectors'])
    short, long = component['axes']
    radius = int(np.ceil(long + 24))
    lo = np.maximum(np.floor(center).astype(int)-radius, 0)
    hi = np.minimum(np.ceil(center).astype(int)+radius+1, 512)
    yy, xx = np.mgrid[lo[0]:hi[0], lo[1]:hi[1]]
    pos = np.stack((yy-center[0], xx-center[1]), -1) @ vectors
    v, u = pos[..., 0], pos[..., 1]
    local = score[lo[0]:hi[0], lo[1]:hi[1]]
    region = (np.abs(v) <= short+10) & (np.abs(u) <= long+20)
    core = (np.abs(v) <= short+2) & (np.abs(u) <= long+2) & (local >= .06)
    output = []
    for level in LEVELS:
        binary = ndi.binary_closing((local >= level) & region, structure=np.ones((3, 3)))
        labels, count = ndi.label(binary, structure=np.ones((3, 3)))
        overlap = np.bincount(labels[core], minlength=count+1)
        overlap[0] = 0
        if count == 0 or overlap.max() == 0:
            output += [0.] * 19
            continue
        selected = labels == np.argmax(overlap)
        a, b, intensity = v[selected], u[selected], local[selected]
        weight = np.maximum(intensity-level/2, 0)**2
        weight /= weight.sum()
        va, ub = np.sum(a*weight), np.sum(b*weight)
        avar, bvar = np.sum((a-va)**2*weight), np.sum((b-ub)**2*weight)
        cov = np.sum((a-va)*(b-ub)*weight)
        # Fit the crack centreline in local coordinates, weighted by residual.
        poly = np.polynomial.polynomial.polyfit(b/max(long, 1), a, 3, w=np.sqrt(weight)) if len(a) > 6 else np.zeros(4)
        curve = np.polynomial.polynomial.polyval(np.linspace(-1, 1, 31), poly)
        output += [float(len(a)), float(intensity.mean()), float(intensity.max()),
                   float(a.min()), float(a.max()), float(b.min()), float(b.max()),
                   float(va), float(ub), float(np.sqrt(avar)), float(np.sqrt(bvar)),
                   float(cov / np.sqrt(max(avar*bvar, 1e-12))),
                   *poly.tolist(), float(np.ptp(curve)),
                   float(np.quantile(a, .9)-np.quantile(a, .1)), float(np.quantile(b, .9)-np.quantile(b, .1))]
    return output


def prepare():
    entries = v2.read(hw2.RESULTS / 'ensemble_geometry/validation_components.json')
    residuals = np.load(v2.CACHE / 'ensemble.npy', mmap_mode='r')
    for i, entry in enumerate(entries):
        score = v2.score_map(residuals[i], 'squared', 3, 8)
        for component in entry['components']:
            component['multiscale'] = feature_block(score, component)
        if i % 100 == 0:
            print('Validation multiscale features', i, flush=True)
    hw2.write_json(OUT / 'validation_components.json', entries)


def eligible(c):
    return c['area'] >= MIN_AREA and c['elongation'] >= MIN_ELONGATION


def inputs(c, form):
    base = geom.features(c, 'pose')
    if form.startswith('baseline'):
        return geom.features(c, 'quadratic' if form == 'baseline_quad' else 'pose')
    if form == 'logquad':
        return geom.features(c, 'quadratic')
    if form == 'compact_axes':
        return geom.features(c, 'quadratic') + c['curve_features'][:4]
    if form == 'polarity':
        return geom.features(c, 'quadratic') + c['polarity']
    if form.startswith('ratio'):
        short, long = c['axes']
        scale = max(long, 1.)
        r = np.array([short, *c['curve_features'][:4], *c['polarity'][:2]]) / scale
        if form == 'ratio_quad':
            return [*r.tolist(), *[float(r[i]*r[j]) for i in range(len(r)) for j in range(i, len(r))], 1/scale]
        return [*r.tolist(), 1/scale]
    multi = c['multiscale']
    if form.startswith('shape'):
        # Smaller alternative: geometric dimensions only, no high-order curve terms.
        return list(c['axes']) + [multi[i*19+j] for i in range(4) for j in (3, 4, 5, 6, 9, 10, 16)]
    return base + multi


def target(entry, c):
    label = entry['label_geometry']
    vectors = np.asarray(c['vectors'])
    shift = (np.asarray(label['center'])-c['center']) @ vectors
    direction = np.asarray(label['vectors'])[:, 1] @ vectors
    if direction[1] < 0:
        direction *= -1
    return [*label['axes'], *shift.tolist(), float(np.arctan2(direction[0], direction[1]))]


def fit(entries, indices, config):
    form, alpha = config['form'], config.get('alpha', 10.)
    if form.startswith('baseline'):
        regressor = geom.fit_calibration(entries, indices, 'quadratic' if form == 'baseline_quad' else 'pose')
    else:
        x, y = [], []
        for i in indices:
            entry = entries[i]
            if 'diagnostic_nearest_component' not in entry:
                continue
            c = entry['components'][entry['diagnostic_nearest_component']]
            if np.linalg.norm(np.asarray(c['center'])-entry['label_geometry']['center']) <= 10:
                x.append(inputs(c, form))
                output = target(entry, c)
                if config.get('axis_only', False) or form == 'logquad':
                    output = output[:2]
                if form == 'logquad':
                    output = np.log(np.maximum(output, .5))
                if form.startswith('ratio'):
                    output = np.array(output[:2]) / max(c['axes'][1], 1.)
                y.append(output)
        estimator = KernelRidge(alpha=alpha, kernel='rbf', gamma=config.get('gamma_factor', 1.)/len(x[0])) if 'kernel' in form else Ridge(alpha=alpha)
        regressor = make_pipeline(StandardScaler(), estimator).fit(x, y)
    classifier = None
    if config.get('filter', False):
        x, y = [], []
        for i in indices:
            entry = entries[i]
            for j, c in enumerate(entry['components']):
                if not eligible(c):
                    continue
                good = (j == entry.get('diagnostic_nearest_component') and
                        np.linalg.norm(np.asarray(c['center'])-entry['label_geometry']['center']) <= 10)
                x.append(inputs(c, 'shape'))
                y.append(int(good))
        classifier = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=1000, random_state=42)).fit(x, y)
    pose = geom.fit_calibration(entries, indices, 'pose') if config.get('pose_correction', False) else None
    return regressor, classifier, pose


def predict(entry, models, config):
    regressor, classifier, pose = models
    form = config['form']
    current = []
    for c in entry['components']:
        if not eligible(c):
            continue
        if classifier is not None and classifier.predict_proba([inputs(c, 'shape')])[0, 1] < .5:
            continue
        value = regressor.predict([inputs(c, form)])[0]
        if form == 'logquad':
            value = np.exp(value)
        if form.startswith('ratio'):
            value = value * max(c['axes'][1], 1.)
        if pose is not None:
            value = np.r_[value[:2], pose.predict([geom.features(c, 'pose')])[0][2:]]
        copy = {k: np.asarray(v) if k in ('center', 'vectors', 'axes') else v for k, v in c.items()}
        copy['axes'] = np.clip(value[:2], [2, 4], [50, 120])
        if len(value) > 2:
            copy['center'] = copy['center'] + np.clip(value[2:4], -10, 10) @ copy['vectors'].T
            a = np.clip(value[4], -.4, .4)
            copy['vectors'] = copy['vectors'] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        current.append(copy)
    return v2.ellipse_prediction(current, MIN_AREA, 0, 0, MIN_ELONGATION)


def metrics(entries, truth, indices, models, config):
    counts = np.zeros(4, np.int64)
    for i in indices:
        counts += v2.direct_metrics(predict(entries[i], models, config), truth[i])
    return counts


def candidates():
    if STAGE == 'multiscale_pose':
        rows = [{'form': 'baseline_quad'}, {'form': 'baseline_pose'}]
        rows += [{'form': f, 'alpha': a} for f in ('shape', 'multi') for a in (10., 100.)]
        rows += [{'form': 'kernel', 'alpha': a} for a in (.1, 1., 10.)]
        return [{**row, 'filter': filtered} for row in rows for filtered in (False, True)]
    if STAGE == 'axes':
        rows = [{'form': 'baseline_quad'}, {'form': 'baseline_pose'}]
        rows += [{'form': f, 'alpha': a, 'axis_only': True} for f in ('compact_axes', 'shape', 'polarity') for a in (1., 10., 100.)]
        rows += [{'form': 'logquad', 'alpha': a} for a in (1., 10.)]
        return [{**row, 'filter': True} for row in rows]
    if STAGE == 'ratios':
        rows = [{'form': 'baseline_quad'}, {'form': 'baseline_pose'}]
        rows += [{'form': f, 'alpha': 1., 'axis_only': True} for f in ('compact_axes', 'polarity')]
        rows += [{'form': f, 'alpha': a, 'axis_only': True} for f in ('ratio_linear', 'ratio_quad') for a in (.1, 1., 10.)]
        rows += [{'form': 'ratio_kernel', 'alpha': a, 'axis_only': True} for a in (.01, .1, 1.)]
        return [{**row, 'filter': True} for row in rows]
    rows = [{'form': 'ratio_kernel', 'alpha': a, 'axis_only': True, 'gamma_factor': g, 'pose_correction': pose}
            for a in (.0001, .001, .01) for g in (.25, 1., 4.) for pose in (False, True)]
    rows.append({'form': 'ratio_kernel', 'alpha': .1, 'axis_only': True})
    return [{**row, 'filter': True} for row in rows]


def polarity_features(residual, c):
    center, vectors = np.asarray(c['center']), np.asarray(c['vectors'])
    short, long = c['axes']
    radius = int(np.ceil(long+10))
    lo, hi = np.maximum(np.floor(center).astype(int)-radius, 0), np.minimum(np.ceil(center).astype(int)+radius+1, 512)
    yy, xx = np.mgrid[lo[0]:hi[0], lo[1]:hi[1]]
    pos = np.stack((yy-center[0], xx-center[1]), -1) @ vectors
    v, u = pos[..., 0], pos[..., 1]
    local = residual[lo[0]:hi[0], lo[1]:hi[1]]
    support = (np.abs(v) < short+4) & (np.abs(u) < long+3)
    moments = []
    for sign in (1, -1):
        weight = np.maximum(sign*local-.015, 0)**2 * support
        total = weight.sum()
        if total < 1e-12:
            moments.append([0., 0., 0., 0.])
        else:
            weight /= total
            moments.append([float(np.sum(v*weight)), float(np.sum(u*weight)), float(total), float(np.max(sign*local*support))])
    dv = moments[0][0]-moments[1][0]
    du = moments[0][1]-moments[1][1]
    p = c['curve_features'][6:10]
    return [float(p[2]*np.sign(dv)), float(p[3]*np.sign(du)), abs(dv), abs(du),
            moments[0][2], moments[1][2], moments[0][3], moments[1][3]]


def enrich_polarity():
    entries = v2.read(OUT / 'validation_components.json')
    a = np.load(v2.CACHE / 'denoise_seed42.npy', mmap_mode='r')
    b = np.load(v2.CACHE / 'denoise_seed123.npy', mmap_mode='r')
    for i, entry in enumerate(entries):
        residual = (a[i]+b[i])/2
        for c in entry['components']:
            c['polarity'] = polarity_features(residual, c)
    hw2.write_json(OUT / 'validation_components.json', entries)


def validate(fold_seed=20261006, filename='nested_cv.json'):
    entries = v2.read(OUT / 'validation_components.json')
    truth = np.load(v2.CACHE / 'truth.npy', mmap_mode='r')
    labels = np.array([e['defective'] for e in entries])
    outer = list(StratifiedKFold(5, shuffle=True, random_state=fold_seed).split(np.arange(len(entries)), labels))
    reports, pooled = [], np.zeros(4, np.int64)
    for fold, (training, validation) in enumerate(outer):
        inner = list(StratifiedKFold(3, shuffle=True, random_state=8800+fold).split(training, labels[training]))
        rows = []
        for config in candidates():
            counts = np.zeros(4, np.int64)
            for a, b in inner:
                model = fit(entries, training[a], config)
                counts += metrics(entries, truth, training[b], model, config)
            rows.append({'config': config, **hw2.confusion_metrics(*counts)})
        selected = max(rows, key=lambda r: r['f1'])['config']
        model = fit(entries, training, selected)
        held = metrics(entries, truth, validation, model, selected)
        training_counts = metrics(entries, truth, training, model, selected)
        pooled += held
        row = {'fold': fold, 'selected': selected, 'inner_candidates': rows,
               'fitting': hw2.confusion_metrics(*training_counts), 'held_out': hw2.confusion_metrics(*held),
               'fitting_indices': training.tolist(), 'held_out_indices': validation.tolist()}
        reports.append(row)
        result = {'stage': STAGE, 'fold_seed': fold_seed, 'folds': reports, 'out_of_fold': hw2.confusion_metrics(*pooled),
                  'protocol': 'Frozen neural weights. Outer fold 5, inner fold 3 chooses all calibration/filter hyperparameters. Conditional on repeated previous validation reuse; no new Test read.'}
        hw2.write_json(OUT / filename, result)
        print(json.dumps({'fold': fold, 'selected': selected, 'fitting_f1': row['fitting']['f1'], 'held_f1': row['held_out']['f1'], 'pooled': result['out_of_fold']['f1']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'validate', 'polarity'])
    parser.add_argument('--stage', choices=['multiscale_pose', 'axes', 'ratios', 'regularization'], default='regularization')
    parser.add_argument('--fold-seed', type=int, default=20261006)
    parser.add_argument('--output-file', default='nested_cv.json')
    args = parser.parse_args()
    STAGE = args.stage
    if Path(args.output_file).name != args.output_file:
        parser.error('output-file must be a JSON filename in the results folder')
    {'prepare': prepare, 'validate': lambda: validate(args.fold_seed, args.output_file), 'polarity': enrich_polarity}[args.command]()

"""Label-assisted validation error attribution, explicitly NOT a predictor."""
from pathlib import Path
import sys
import json
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from sklearn.model_selection import StratifiedKFold
import hw2
import optimize_hw2 as v2
import geometry_hw2 as geom

entries = v2.read(ROOT / 'results/ensemble_geometry/validation_components.json')
truth = np.load(v2.CACHE / 'truth.npy', mmap_mode='r')
labels = [e['defective'] for e in entries]
counts = {key: np.zeros(4, np.int64) for key in ('baseline', 'oracle_axes_only', 'oracle_center_only', 'oracle_orientation_only', 'oracle_all_geometry')}
geom.MIN_AREA, geom.MIN_ELONGATION = 12, 1.5
for training, validation in StratifiedKFold(5, shuffle=True, random_state=20261006).split(entries, labels):
    model = geom.fit_calibration(entries, training, 'pose')
    for i in validation:
        entry = entries[i]
        baseline = geom.corrected_prediction(entry, model, 'pose')
        counts['baseline'] += v2.direct_metrics(baseline, truth[i])
        components = []
        for j, c in enumerate(entry['components']):
            copy = {k: np.asarray(v) if k in ('center', 'vectors', 'axes') else v for k, v in c.items()}
            value = model.predict([geom.features(c, 'pose')])[0]
            copy['axes'] = np.clip(value[:2], [2, 4], [50, 120])
            copy['center'] = copy['center'] + np.clip(value[2:4], -8, 8) @ copy['vectors'].T
            a = np.clip(value[4], -.35, .35)
            copy['vectors'] = copy['vectors'] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            components.append(copy)
        for method, keys in [('oracle_axes_only', ['axes']), ('oracle_center_only', ['center']),
                             ('oracle_orientation_only', ['vectors']), ('oracle_all_geometry', ['axes', 'center', 'vectors'])]:
            altered = [c.copy() for c in components]
            j = entry.get('diagnostic_nearest_component')
            if j is not None and np.linalg.norm(np.array(entry['components'][j]['center'])-entry['label_geometry']['center']) < 10:
                for key in keys:
                    altered[j][key] = np.asarray(entry['label_geometry'][key])
            prediction = v2.ellipse_prediction(altered, 12, 0, 0, 1.5)
            counts[method] += v2.direct_metrics(prediction, truth[i])
result = {'warning': 'Oracle cases read held-out labels only to attribute errors. They are NOT implementable predictions and must never be reported as achieved performance.',
          'validation_only': True, 'cases': {key: hw2.confusion_metrics(*value) for key, value in counts.items()}}
hw2.write_json(ROOT / 'results/multiscale_v4/oracle_diagnostic_not_model.json', result)
print(json.dumps({key: value['f1'] for key, value in result['cases'].items()}))

import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold
import geometry_hw2 as geom
import optimize_hw2 as v2
import hw2

entries = v2.read(ROOT / 'results/multiscale_v4/validation_components.json')
truth = np.load(v2.CACHE / 'truth.npy', mmap_mode='r')
images = np.load(v2.CACHE / 'images.npy', mmap_mode='r')
residual = np.load(v2.CACHE / 'ensemble.npy', mmap_mode='r')
all_rows = []
for training, validation in StratifiedKFold(5, shuffle=True, random_state=20261006).split(entries, [e['defective'] for e in entries]):
    model = geom.fit_calibration(entries, training, 'quadratic')
    for i in validation:
        e = entries[i]
        if 'diagnostic_nearest_component' not in e:
            continue
        c = e['components'][e['diagnostic_nearest_component']]
        p = model.predict([geom.features(c, 'quadratic')])[0]
        y = e['label_geometry']['axes']
        all_rows.append({'index': int(i), 'source_axes': c['axes'], 'label_axes': y, 'predicted_axes': p.tolist(),
                         'relative_error': float(np.mean(np.abs(np.log(np.maximum(p, .1)/y)))) if min(y) > 0 else None})
all_rows.sort(key=lambda r: r['relative_error'] if r['relative_error'] is not None else float('inf'), reverse=True)
hw2.write_json(ROOT / 'results/multiscale_v4/axis_diagnostic.json', all_rows)
print('Worst validation geometry errors:', all_rows[:8], flush=True)
fig, axes = plt.subplots(4, 3, figsize=(10, 12))
for r, ax in zip(all_rows[:12], axes.ravel()):
    i = r['index']
    center = np.array(entries[i]['label_geometry']['center']).astype(int)
    lo, hi = np.maximum(center-65, 0), np.minimum(center+65, 512)
    ax.imshow(images[i][lo[0]:hi[0], lo[1]:hi[1]], cmap='gray', vmin=0, vmax=1)
    ax.contour(truth[i][lo[0]:hi[0], lo[1]:hi[1]], levels=[.5], colors=['lime'], linewidths=1)
    c = entries[i]['components'][entries[i]['diagnostic_nearest_component']]
    current = {k: np.asarray(v) if k in ('center', 'axes', 'vectors') else v for k, v in c.items()}
    current['axes'] = np.asarray(r['predicted_axes'])
    pred = v2.ellipse_prediction([current], 12, 0, 0, 1.5)
    ax.contour(pred[lo[0]:hi[0], lo[1]:hi[1]], levels=[.5], colors=['red'], linewidths=1)
    ax.set_title(f"val {i} / weak axes {np.round(r['label_axes'], 1)}\npred {np.round(r['predicted_axes'], 1)}", fontsize=9)
    ax.axis('off')
fig.tight_layout()
fig.savefig(ROOT / 'results/multiscale_v4/axis_errors.png', dpi=140)

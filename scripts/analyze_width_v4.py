import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
import optimize_hw2 as v2

entries = v2.read(ROOT / 'results/multiscale_v4/validation_components.json')
x, y, rows = [], [], []
for entry in entries:
    if 'diagnostic_nearest_component' not in entry:
        continue
    c = entry['components'][entry['diagnostic_nearest_component']]
    if np.linalg.norm(np.array(c['center']) - entry['label_geometry']['center']) > 10:
        continue
    direction = np.array(c['vectors'])[:, 1]
    angle = np.arctan2(direction[0], direction[1])
    short, long = c['axes']
    w, h = entry['label_geometry']['axes']
    rows.append([angle, short, long, w, h])
    x.append([short, long, short**2, long**2, short*long, np.sqrt(c['area']),
              np.cos(2*angle), np.sin(2*angle), long*np.cos(2*angle), long*np.sin(2*angle),
              np.cos(4*angle), np.sin(4*angle), long*np.cos(4*angle), long*np.sin(4*angle)])
    y.append([w, h])
x, y = np.array(x), np.array(y)
for subset in (6, 10, 14):
    pred = cross_val_predict(make_pipeline(StandardScaler(), Ridge(alpha=10)), x[:, :subset], y,
                             cv=KFold(5, shuffle=True, random_state=20261006))
    print('features', subset, 'MAE', np.mean(np.abs(pred-y), axis=0), 'ratio error', np.mean(np.abs(pred[:, 0]-y[:, 0])/y[:, 1]), flush=True)
print('rows angle, detected short/long, annotated short/long:', np.round(rows[:12], 2).tolist())

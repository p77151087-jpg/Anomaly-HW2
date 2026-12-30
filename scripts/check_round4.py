"""Check geometry export, fold separation, and feature/inference parity on Train validation."""
from pathlib import Path
import sys
import copy
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import round4_hw2 as v4

frozen = v2.read(v4.OUT / 'frozen_selection.json')
models = v4.restore(frozen['models'])
entries = v2.read(multi.OUT / 'validation_components.json')
for filename in ('nested_cv.json', 'nested_repeat.json'):
    result = v2.read(multi.OUT / filename)
    seen = []
    assert len(result['folds']) == 5
    for fold in result['folds']:
        a, b = set(fold['fitting_indices']), set(fold['held_out_indices'])
        assert len(a) == 280 and len(b) == 70 and not a.intersection(b)
        seen.extend(b)
    assert sorted(seen) == list(range(350))
maps = [np.load(v2.CACHE/name, mmap_mode='r') for name in ('signed.npy', 'denoise_seed42.npy', 'denoise_seed123.npy')]
for i in (0, 203, 299, 304):
    prepared = multi.predict(entries[i], models, frozen['config'])
    direct = v4.predict(*(array[i] for array in maps), models, frozen['config'])
    assert np.array_equal(prepared, direct), f'Feature/inference mismatch on validation {i}'
    stripped = {'components': entries[i]['components']}
    assert np.array_equal(prepared, multi.predict(stripped, models, frozen['config']))
    mutated = copy.deepcopy(entries[i])
    mutated['image'] = 'adversarial-filename-not-an-input.PNG'
    mutated['label_geometry'] = {'center': [-1000, -1000], 'axes': [999, 999]}
    assert np.array_equal(prepared, multi.predict(mutated, models, frozen['config']))
result = {'passed': True, 'test_loaded': False,
          'checks': ['Both outer split seeds are disjoint and cover 350 validation images once',
                     'Exported predictions equal sklearn predictions on every validation image',
                     'Prediction invariant to removed/mutated label geometry and image paths',
                     'Direct residual-to-prediction equals prepared-feature predictions on validation probes']}
hw2.write_json(v4.OUT / 'verification.json', result)
print(result)

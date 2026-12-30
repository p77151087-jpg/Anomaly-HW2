"""Plots of measured validation and fixed Test examples, never used for selection."""
from pathlib import Path
import json
import os
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    results = ROOT / 'results'
    destination = results / 'figures'
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for filename, title, ax in zip(('nested_cv.json', 'nested_repeat.json'), ('Split seed 20261006', 'Split seed 20261016'), axes):
        data = read(results / 'multiscale_v4' / filename)
        x = np.arange(5)
        for shift, key, label, color in ((-.18, 'fitting', 'Fitting', '#9CB6C8'), (.18, 'held_out', 'Held-out', '#2D5C78')):
            bars = ax.bar(x+shift, [r[key]['f1'] for r in data['folds']], .36, label=label, color=color)
            if key == 'held_out':
                ax.bar_label(bars, fmt='%.3f', fontsize=8, padding=2)
        ax.axhline(.96, color='#AA5435', ls='--', linewidth=1)
        ax.set_xticks(x, [str(i+1) for i in x])
        ax.set(xlabel='Outer fold', title=title, ylim=(0, 1.06))
        ax.legend(fontsize=8, loc='lower left')
    axes[0].set_ylabel('Pixel F1')
    fig.tight_layout()
    fig.savefig(destination / 'round4_cross_validation.png', dpi=170)
    plt.close(fig)
    old = np.load(results / 'optimization_v3/test_examples.npz')
    new = np.load(results / 'optimization_v4/test_examples.npz')
    assert np.array_equal(old['indices'], new['indices'])
    records = read(results / 'splits.json')['test']
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.8))
    for row, i in enumerate((1, 2)):
        centre = np.argwhere(new['truth'][i]).mean(0).astype(int)
        lo, hi = np.maximum(centre-64, 0), np.minimum(centre+64, 512)
        for col, values in enumerate((new['image'], new['truth'], old['prediction'], new['prediction'])):
            axes[row, col].imshow(values[i][lo[0]:hi[0], lo[1]:hi[1]], cmap='gray', vmin=0, vmax=1)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[row, 0].set_ylabel(Path(records[new['indices'][i]]['image']).name)
    for ax, title in zip(axes[0], ('Image crop', 'Weak ellipse mask', 'Round 3', 'Round 4')):
        ax.set_title(title)
    fig.tight_layout(pad=.7)
    fig.savefig(destination / 'round4_test_crops.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()

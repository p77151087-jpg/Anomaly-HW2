"""Plot measured third-round evidence; no model or threshold selection."""
import json
from pathlib import Path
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
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for seed, ax in zip((42, 123), axes):
        history = read(results / f'denoise_seed{seed}/history.json')
        ax.semilogy([h['epoch'] for h in history], [h['training_objective'] for h in history], label='Train patches')
        ax.semilogy([h['epoch'] for h in history], [h['validation']['objective'] for h in history], label='Fixed normal validation')
        ax.set(xlabel='Epoch', ylabel='Synthetic repair objective', title=f'Denoising AE / seed {seed}')
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(destination / 'round3_learning_curves.png', dpi=170)
    plt.close(fig)
    selection = read(results / 'optimization_v3/frozen_selection.json')
    rows = selection['candidates']
    fig, ax = plt.subplots(figsize=(9, 3.5))
    labels = ['E7 geometry', 'DAE 42', 'DAE 123', 'DAE + pose', 'E7 + trees', 'DAE + trees', 'Ensemble']
    x = np.arange(len(rows))
    for offset, key, label, color in ((-.19, 'pooled_fit', 'Fitting folds', '#93ADC0'), (.19, 'out_of_fold', 'Held-out folds', '#285D7D')):
        bars = ax.bar(x+offset, [r[key]['f1'] for r in rows], .38, label=label, color=color)
        ax.bar_label(bars, fmt='%.3f', fontsize=8, padding=3)
    ax.set_xticks(x, labels, rotation=12)
    ax.set(ylabel='Pixel F1', ylim=(0, 1.02))
    ax.axhline(.96, ls='--', color='#AA5435', label='Pixel target 0.96')
    ax.legend(ncols=3, fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(destination / 'round3_validation.png', dpi=170)
    plt.close(fig)
    old = np.load(results / 'optimization_v2/test_examples.npz')
    new = np.load(results / 'optimization_v3/test_examples.npz')
    assert np.array_equal(old['indices'], new['indices'])
    records = read(results / 'splits.json')['test']
    fig, axes = plt.subplots(3, 4, figsize=(9, 6.6))
    for i, index in enumerate(new['indices']):
        for j, array in enumerate((new['image'], new['truth'], old['prediction'], new['prediction'])):
            axes[i, j].imshow(array[i], cmap='gray', vmin=0, vmax=1)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
        axes[i, 0].set_ylabel(Path(records[index]['image']).name)
    for ax, label in zip(axes[0], ('Image', 'Weak ellipse mask', 'Round 2', 'Round 3')):
        ax.set_title(label)
    fig.tight_layout(pad=.6)
    fig.savefig(destination / 'round3_test_examples.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()

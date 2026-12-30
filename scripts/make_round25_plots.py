"""Plot common clean normal MSE and held-out F1 from verified FFL records."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/optimization_v25'
OUT = ROOT / 'results/figures'
read = lambda path: json.loads(path.read_text(encoding='utf-8'))


def main():
    verified = read(DATA / 'verification.json')
    assert verified['passed'] and not verified['official_test_loaded']
    OUT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for ax, seed in zip(axes, [42, 123]):
        for name, path, color in [
            ('MSE', ROOT / f'results/optimization_v12/ae_dropout_00_seed{seed}/history.json', '#286aa6'),
            ('MSE + FFL', DATA / f'ffl_seed{seed}/history.json', '#b7632d')]:
            history = read(path)
            assert len(history) == 20
            epochs = [row['epoch'] for row in history]
            ax.plot(epochs, [r['normal_validation']['mse'] for r in history], color=color,
                    label=name + ' normal validation')
            ax.plot(epochs, [r['normal_eval_train_probe']['mse'] for r in history], color=color,
                    ls='--', label=name + ' training probe')
        ax.set_title(f'AE initialization {seed}')
        ax.set_xlabel('Epoch (fixed checkpoint at 20)')
        ax.set_ylabel('Clean eval-mode normal MSE')
        ax.set_yscale('log')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'round25_normal_mse.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    for ax, seed in zip(axes, [42, 123]):
        for fold_seed, color in [(20261006, '#286aa6'), (20261016, '#b7632d')]:
            lookup = {r['arm']: r for r in verified['rows']
                      if r['training_seed'] == seed and r['fold_seed'] == fold_seed}
            original = lookup['primary']['original_f1']
            values = [original, lookup['0']['held_out']['f1'], lookup['1']['held_out']['f1'],
                      lookup['primary']['held_out']['f1']]
            ax.plot(range(4), values, 'o-', color=color, label=f'Partition {fold_seed}')
            ax.axhline(original, color=color, ls=':', alpha=.7)
        ax.set_xticks(range(4), ['Original AE', 'Matched MSE', 'MSE + FFL', 'Inner selected'], rotation=18)
        ax.set_title(f'AE initialization {seed}')
        ax.set_ylabel('Pooled held-out pixel F1')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / 'round25_validation.png', dpi=180)
    plt.close(fig)
    print('Created two Round25 plots from verified records.')


if __name__ == '__main__':
    main()

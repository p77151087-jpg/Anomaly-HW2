"""Independent FFL loss/gradient checks before any Round25 defect scoring."""
from pathlib import Path
import hashlib
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import fourier_v25 as new


def independent(prediction, target):
    """Float64 NumPy full FFT and the gradient with frequency weights frozen."""
    error = np.asarray(prediction, np.float64) - np.asarray(target, np.float64)
    frequency = np.fft.fft2(error, axes=(-2, -1), norm='ortho')
    magnitude = np.abs(frequency)
    maximum = magnitude.max(axis=(-2, -1), keepdims=True)
    weight = np.divide(magnitude, maximum, out=np.zeros_like(magnitude), where=maximum > 0)
    loss = float(np.mean(weight * magnitude ** 2))
    gradient = 2 * np.fft.ifft2(weight * frequency, axes=(-2, -1), norm='ortho').real / error.size
    return loss, gradient, float(np.mean(magnitude ** 2)), weight


def math_checks(device):
    rng = np.random.default_rng(2525)
    loss_errors, gradient_errors, parseval_errors = [], [], []
    for shape in [(2, 2, 32, 32), (2, 1, 512, 512)]:
        x = rng.random(shape, dtype=np.float32)
        y = rng.random(shape, dtype=np.float32)
        pred = torch.tensor(y, device=device, requires_grad=True)
        target = torch.from_numpy(x).to(device)
        loss = new.focal_frequency(pred, target)
        gradient, = torch.autograd.grad(loss, pred)
        expected, analytic, uniform, weights = independent(y, x)
        err = abs(float(loss.detach()) - expected)
        graderr = float(np.max(np.abs(gradient.cpu().numpy() - analytic)))
        mse = float(np.mean((np.asarray(y, np.float64) - x) ** 2))
        assert err < 2e-6 and graderr < 2e-7
        assert abs(uniform - mse) < 1e-12
        assert 0 < expected < mse and np.std(weights) > 0
        assert torch.isfinite(gradient).all() and float(gradient.norm()) > 0
        loss_errors.append(err)
        gradient_errors.append(graderr)
        parseval_errors.append(abs(uniform - mse))
    equal = torch.from_numpy(rng.random((2, 1, 512, 512), dtype=np.float32)).to(device).requires_grad_()
    zero = new.focal_frequency(equal, equal.detach())
    zero_gradient, = torch.autograd.grad(zero, equal)
    assert float(zero.detach()) == 0 and torch.isfinite(zero_gradient).all() and float(zero_gradient.abs().max()) == 0
    # A spatial impulse has constant spectral magnitudes: FFL then equals MSE.
    impulse = torch.zeros((1, 1, 512, 512), device=device)
    impulse[0, 0, 17, 29] = .75
    impulse_loss = float(new.focal_frequency(impulse, torch.zeros_like(impulse)))
    impulse_mse = float(impulse.square().mean())
    assert abs(impulse_loss - impulse_mse) < 1e-10
    half = torch.tensor(rng.random((2, 1, 512, 512), dtype=np.float32), device=device).half()
    half_target = torch.zeros_like(half)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
        mixed = new.focal_frequency(half, half_target)
    precise = new.focal_frequency(half.float(), half_target.float())
    assert mixed.dtype == torch.float32 and float(mixed) == float(precise)
    return dict(independent_loss_max_error=max(loss_errors), independent_detached_gradient_max_error=max(gradient_errors),
                parseval_max_error=max(parseval_errors), identity_ffl=0., identity_gradient=0.,
                uniform_frequency_ffl_equals_mse=True, nonuniform_ffl_differs_from_mse=True,
                full_resolution_512_fft_verified=True, fp32_fft_under_amp_verified=True)


def main():
    new.guard()
    protocol = new.prepare()
    assert new.LOSS_WEIGHT == 1. and len(new.ARMS) == 2
    assert new.SEEDS == (42, 123) and new.FOLDS == (20261006, 20261016)
    assert new.controls.CONFIG.epochs == 20 and new.controls.CONFIG.image_size == 512
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checked = math_checks(device)
    orders = 0
    for seed in new.SEEDS:
        new.hw2.seed_everything(seed)
        model = new.controls.DropoutAutoencoder(0.).to(device)
        prior = new.v2.read(new.directory('mse', seed) / 'training_result.json')
        assert new.controls.weights_sha(model.state_dict()) == prior['initial_weights_sha256']
        generator = torch.Generator().manual_seed(seed)
        history = new.v2.read(new.directory('mse', seed) / 'history.json')
        assert [r['epoch'] for r in history] == list(range(1, 21))
        for row in history:
            indices = torch.randperm(800, generator=generator).numpy()
            assert hashlib.sha256(indices.tobytes()).hexdigest() == row['minibatch_order_sha256']
            orders += 1
        del model
    records = new.v2.read(new.hw2.RESULTS / 'splits.json')['train_normal']
    sample, _ = new.hw2.load_arrays(records[:1], 512, masks=False)
    new.hw2.seed_everything(42)
    model = new.controls.DropoutAutoencoder(0.).to(device)
    target = torch.from_numpy(sample).to(device)
    pred = model(target)
    terms = [torch.nn.functional.mse_loss(pred, target), new.focal_frequency(pred, target)]
    norms = []
    for term in terms:
        gradients = torch.autograd.grad(term, list(model.parameters()), retain_graph=True)
        norm = float(torch.sqrt(sum(g.square().sum() for g in gradients)))
        assert np.isfinite(norm) and norm > 0
        norms.append(norm)
    blocked = False
    try:
        open(new.ROOT / 'data/Class8/Test/0001.PNG', 'rb')
    except RuntimeError as exc:
        blocked = 'Round25 forbids' in str(exc)
    assert blocked
    empty = new.fit_models([dict(components=[])], [0], protocol['geometry_config'])
    assert not new.multi.predict({'components': []}, empty, protocol['geometry_config']).any()
    result = dict(passed=True, input_protocol_sha256=new.sha(new.OUT / 'input_protocol.json'), **checked,
                  mse_and_ffl_parameter_gradient_norms=norms, matched_initialization=True,
                  matched_minibatch_orders_verified=orders, empty_training_policy_checked=True,
                  test_guard_verified=True, official_test_loaded=False)
    new.hw2.write_json(new.OUT / 'preflight.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()

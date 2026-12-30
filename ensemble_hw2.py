"""Fixed equal-weight residual agreement; no test-based weight optimization."""
import numpy as np
import optimize_hw2 as v2


def combine(original, denoised42, denoised123):
    return np.sqrt(np.abs(original) * (np.abs(denoised42) + np.abs(denoised123)) / 2)


def cache_validation():
    sources = [np.load(v2.CACHE / name, mmap_mode="r") for name in
               ("signed.npy", "denoise_seed42.npy", "denoise_seed123.npy")]
    output = np.lib.format.open_memmap(v2.CACHE / "ensemble.npy", mode="w+", dtype=np.float32, shape=sources[0].shape)
    for start in range(0, len(output), 8):
        output[start:start+8] = combine(*(r[start:start+8] for r in sources))
    output.flush()
    print("Fixed residual ensemble cached on validation only", flush=True)


if __name__ == "__main__":
    cache_validation()

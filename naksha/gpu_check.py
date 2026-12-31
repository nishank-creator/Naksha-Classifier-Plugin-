"""Check that the GPU gap fill works on this PC and time it against the CPU.

Run with Naksha's Python:   python gpu_check.py
"""
import time

import numpy as np

from grid_fill import gpu_name, near_ground


def main(count=20_000_000):
    name = gpu_name()
    import torch
    print('PyTorch', torch.__version__, '| CUDA', torch.version.cuda)
    print('GPU:', name or 'none usable - the plugin will use the CPU')
    random = np.random.default_rng(1)
    xyz = random.random((count, 3)) * (1000.0, 1000.0, 3.0)
    ground = np.arange(0, count, 3)
    rest = np.setdiff1d(np.arange(count), ground, assume_unique=True)
    results = {}
    for device in ['cpu'] + (['cuda'] if name else []):
        near_ground(xyz, ground[:1000], rest[:1000], 0.3, device=device)
        start = time.time()
        results[device] = near_ground(xyz, ground, rest, 0.3, device=device)
        print(f'{device:5s} {time.time() - start:6.2f} s for {count:,} points')
    if name:
        different = int((results['cpu'] != results['cuda']).sum())
        print('GPU and CPU results differ on', f'{different:,}', 'points')


if __name__ == '__main__':
    main()

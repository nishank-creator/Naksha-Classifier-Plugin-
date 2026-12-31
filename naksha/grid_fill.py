"""Ground gap fill on a height grid, on an NVIDIA GPU when one is usable.

The ground surface is the mean ground height per cell, spread into nearby empty
cells and read back with bilinear interpolation. The same code runs on the CPU.
"""
import os
from functools import lru_cache

import numpy as np

CHUNK = 4_000_000        # points per transfer; keeps GPU memory bounded
MAX_CELLS = 40_000_000


@lru_cache(maxsize=1)
def gpu_name():
    """Name of the GPU the fill will use, or None for the CPU."""
    if os.environ.get('NAKSHA_PLUGIN_NO_GPU', '').strip().lower() in ('1', 'true', 'yes', 'on'):
        return None
    try:
        import torch
        if torch.cuda.is_available():
            # A PyTorch build too old for the card fails on the first kernel.
            torch.ones(8, device='cuda').sum().item()
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return None


def near_ground(xyz, surface, candidates, height, check_cancel=lambda: None,
                device=None, cell=1.0, below=0.5, reach=32):
    """Candidates within *height* above (or *below* under) the ground grid.

    Raises when PyTorch is missing, the grid is too large or the device fails;
    the caller then falls back to the triangulated method.
    """
    import torch
    import torch.nn.functional as F
    if device is None:
        name = gpu_name()
        device = 'cuda' if name else 'cpu'
        print(f'[Naksha] Ground gap fill on {name or "CPU"}')
    near = np.zeros(len(candidates), dtype=bool)
    if len(surface) < 3 or not len(candidates):
        return near
    origin = xyz[surface].min(axis=0)
    size = np.floor((xyz[surface, :2].max(axis=0) - origin[:2]) / cell).astype(np.int64) + 1
    nx, ny = int(size[0]), int(size[1])
    if nx * ny > MAX_CELLS:
        raise MemoryError('Ground grid is too large.')

    def load(rows):
        return torch.from_numpy((xyz[rows] - origin).astype(np.float32)).to(device)

    total = torch.zeros(nx * ny, device=device)
    count = torch.zeros(nx * ny, device=device)
    for start in range(0, len(surface), CHUNK):
        check_cancel()
        points = load(surface[start:start + CHUNK])
        i = (points[:, 0] / cell).long().clamp(0, nx - 1)
        j = (points[:, 1] / cell).long().clamp(0, ny - 1)
        key = i * ny + j
        total.index_add_(0, key, points[:, 2])
        count.index_add_(0, key, torch.ones_like(points[:, 2]))
    z = (total / count.clamp(min=1)).view(1, 1, nx, ny)
    known = (count > 0).float().view(1, 1, nx, ny)
    for _ in range(reach):                 # spread heights into empty cells
        check_cancel()
        weight = F.avg_pool2d(known, 3, 1, 1)
        spread = F.avg_pool2d(z * known, 3, 1, 1)
        new = (known == 0) & (weight > 0)
        z = torch.where(new, spread / weight.clamp(min=1e-9), z)
        known = torch.where(new, torch.ones_like(known), known)
    known = known.view(nx, ny)

    for start in range(0, len(candidates), CHUNK):
        check_cancel()
        points = load(candidates[start:start + CHUNK])
        u = points[:, 0] / cell
        v = points[:, 1] / cell
        inside = (u >= 0) & (u < nx) & (v >= 0) & (v < ny)
        inside &= known[u.long().clamp(0, nx - 1), v.long().clamp(0, ny - 1)] > 0
        grid = torch.stack(((v - 0.5) / max(ny - 1, 1) * 2 - 1,
                            (u - 0.5) / max(nx - 1, 1) * 2 - 1), 1).view(1, 1, -1, 2)
        surf = F.grid_sample(z, grid, align_corners=True, padding_mode='border').view(-1)
        rise = points[:, 2] - surf
        take = inside & (rise <= height) & (rise >= -below)
        near[start:start + len(points)] = take.cpu().numpy()
    return near

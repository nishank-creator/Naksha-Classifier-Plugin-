import numpy as np
from naksha import core as c
from naksha import gpu_groups as g
from naksha import wires_poles as w
import os

rng = np.random.default_rng(27)
xy = rng.uniform(0, 200, (10000, 2))
first = c.Delaunay(xy[:-100])
original = first.transform
second = c.Delaunay(xy)
c._reuse_transforms(first, second)
np.testing.assert_equal(second.transform, c.Delaunay(xy).transform)
z = np.sin(xy[:,0]) + np.cos(xy[:,1])
q = rng.uniform(-1, 201, (30000, 2))
ground = np.c_[xy,z]
np.testing.assert_allclose(c._ground_surface_z(ground,q,direct=True),
                           c._ground_surface_z(ground,q), atol=1e-9, equal_nan=True)
pts = rng.uniform([0,0,0],[400,100,8],(240000,3))
pts[:5] = [[0,0,0],[1,0,0],[2,0,0],[3,0,0],[3,0,0]]
gpu = g.components(pts,1.,lambda:False)
os.environ['NAKSHA_PLUGIN_NO_GPU']='1'
cpu = w._linked_components(pts,1.,lambda:False)
if gpu is not None:
    np.testing.assert_equal(cpu[1],gpu[1])
    print('GPU parity OK')
print('TIN and height checks OK')

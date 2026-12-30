import numpy as np
from naksha import core
rng = np.random.default_rng(315)
vertices = rng.uniform(0, 100, size=(1500, 2))
mesh = core.Delaunay(vertices)
edges = vertices[mesh.simplices[:, :2]].mean(axis=1)
for points in (rng.uniform(0, 100, (50000, 2)),
               np.tile(np.vstack([edges, vertices]), (8, 1)),
               rng.uniform(-50, 150, (50000, 2))):
    expected = mesh.find_simplex(points, tol=1e-9)
    for workers in (1, 2, 8):
        np.testing.assert_array_equal(core._search_faces(mesh, points, workers), expected)
for k in (100, 200, 400):
    previous = core.Delaunay(vertices[:-k])
    _ = previous.transform
    current = core.Delaunay(vertices)
    core._reuse_transforms(previous, current)
    np.testing.assert_equal(current.transform, mesh.transform)
print("Serial and parallel triangle lookup and reuse OK")
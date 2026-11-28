"""Sample a seam and its inward material normals on a triangulated flat panel."""

import numpy as np

OFFSETS = (5, 15, 30)
N = 32


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def panel_probes(flat, faces, world, boundary, segments, alpha):
    tri = flat[faces]
    a, b, c = tri.transpose(1, 0, 2)
    u, v = b - a, c - a
    det = cross(u, v)
    if np.any(abs(det) < 1e-12):
        raise ValueError("Degenerate flat triangle")
    keys = {}
    for face in faces:
        for x, y, z in (face, np.roll(face, -1), np.roll(face, -2)):
            key = tuple(sorted((int(x), int(y))))
            keys.setdefault(key, []).append(z)
    boundary_edges = np.array([k for k, hits in keys.items() if len(hits) == 1])
    p, q = flat[boundary_edges].transpose(1, 0, 2)
    arrays = {off: np.full((len(alpha), 3), np.nan) for off in (0, *OFFSETS)}
    for j, (i, t) in enumerate(zip(segments, alpha, strict=True)):
        k, h = boundary[i : i + 2]
        arrays[0][j] = world[k] * (1 - t) + world[h] * t
        adjacent = keys.get(tuple(sorted((k, h))), [])
        if len(adjacent) != 1:
            continue
        loc = flat[k] * (1 - t) + flat[h] * t
        direction = flat[h] - flat[k]
        inward = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
        inward *= np.sign((flat[adjacent[0]] - loc) @ inward)
        # Stop at the first boundary crossing, including a re-entry into a concave panel.
        den = cross(inward, q - p)
        safe = abs(den) > 1e-10
        line_t = cross(p[safe] - loc, q[safe] - p[safe]) / den[safe]
        seg_t = cross(p[safe] - loc, inward) / den[safe]
        hit = line_t[(line_t > 1e-6) & (seg_t >= -1e-9) & (seg_t <= 1 + 1e-9)]
        limit = hit.min(initial=np.inf)
        for offset in OFFSETS:
            if offset >= limit - 1e-7:
                continue
            probe = loc + inward * offset
            w1 = cross(probe - a, v) / det
            w2 = cross(u, probe - a) / det
            weights = np.stack((1 - w1 - w2, w1, w2), axis=1)
            ind = np.flatnonzero(np.min(weights, axis=1) >= -1e-8)
            if not len(ind):
                raise ValueError("Interior point missing from the panel mesh")
            idx = ind[0]
            if np.linalg.norm(weights[idx] @ tri[idx] - probe) > 1e-6:
                raise ValueError("Probe reconstruction differs")
            arrays[offset][j] = weights[idx] @ world[faces[idx]]
    return arrays

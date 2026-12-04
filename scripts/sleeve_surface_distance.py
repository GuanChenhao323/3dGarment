"""Read the shortest within-panel tape between two fractional seam stations."""

from itertools import product

import igl
import numpy as np


def station_on_edge(xyz, ids, fraction):
    ds = np.linalg.norm(np.diff(xyz[ids], axis=0), axis=1)
    if not len(ds) or ds.min() < 1e-10:
        raise ValueError("Collapsed station edge")
    cumulative = np.r_[0, np.cumsum(ds)]
    distance = fraction * cumulative[-1]
    i = min(np.searchsorted(cumulative, distance, side="right") - 1, len(ds) - 1)
    return int(ids[i]), int(ids[i + 1]), (distance - cumulative[i]) / ds[i]


def insert_station(points, faces, a, b, weight):
    if weight < 1e-9:
        return a
    if weight > 1 - 1e-9:
        return b
    adjacent = [i for i, f in enumerate(faces) if a in f and b in f]
    if len(adjacent) != 1:
        raise ValueError("Station is not on a panel boundary")
    index = adjacent[0]
    f = faces[index]
    c = next(v for v in f if v != a and v != b)
    mid = len(points)
    points.append((1 - weight) * points[a] + weight * points[b])
    if f[(f.index(a) + 1) % 3] != b:
        a, b = b, a
    faces[index] = [a, mid, c]
    faces.append([mid, b, c])
    return mid


def distance(xyz, faces, edges, fraction, station_coords=None):
    points = list(xyz)
    triangles = faces.tolist()
    coords = xyz if station_coords is None else station_coords
    fractions = np.broadcast_to(fraction, (2,))
    tips = [
        insert_station(points, triangles, *station_on_edge(coords, e, f))
        for e, f in zip(edges, fractions, strict=True)
    ]
    pts = np.asarray(points, dtype=float)
    if pts.shape[1] == 2:
        pts = np.column_stack((pts, np.zeros(len(pts))))
    direct = float(np.linalg.norm(pts[tips[0]] - pts[tips[1]]))
    fs = np.asarray(triangles, dtype=np.int64)
    tri = pts[fs]
    if (
        np.min(
            np.linalg.norm(
                np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
            )
        )
        < 1e-10
    ):
        return None, direct
    val = igl.exact_geodesic(
        pts,
        fs,
        VS=np.array([tips[0]], dtype=np.int64),
        VT=np.array([tips[1]], dtype=np.int64),
    )[0]
    if not np.isfinite(val) or val < direct - 1e-5 or val > 1e8:
        return None, direct
    return float(val), direct


def station_edges(panel, cap):
    corners = {panel.edges[cap].vertex_range[i] for i in (0, -1)}
    edges = []
    for j in (cap - 1, cap + 1):
        ids = np.asarray(panel.edges[j % len(panel.edges)].vertex_range, dtype=int)
        if ids[-1] in corners:
            ids = ids[::-1]
        if ids[0] not in corners or ids[-1] in corners:
            raise ValueError("Ambiguous sleeve cap junction")
        edges.append(ids)
    return edges


def registered_patch(faces, hits, final, archive):
    coords = np.full((len(hits), 3), np.nan)
    for idx, vertices in enumerate(hits):
        if not len(vertices):
            return None, "unmatched_panel_vertex"
        positions = final[vertices]
        if np.linalg.norm(positions - positions[0], axis=1).max() > 0.001:
            return None, "ambiguous_panel_vertex"
        coords[idx] = positions.mean(axis=0)
    for f in faces:
        if not any(tuple(sorted(p)) in archive for p in product(*(hits[i] for i in f))):
            return None, "unmatched_panel_face"
    return coords, ""

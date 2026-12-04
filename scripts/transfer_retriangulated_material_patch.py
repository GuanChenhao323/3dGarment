"""Transfer an initial drape only across matching bounded, planar material patches."""

from collections import Counter, defaultdict

import igl
import numpy as np
from scipy.spatial import cKDTree

TOL_CM = 0.001  # 0.01 mm


def keyed(face):
    i = int(np.argmin(face))
    return tuple(np.roll(face, -i))


def changed_components(f, unchanged):
    todo = set(range(len(f))) - unchanged
    around = defaultdict(list)
    for k in todo:
        face = f[k]
        for a, b in zip(face, np.roll(face, -1), strict=True):
            around[tuple(sorted((a, b)))].append(k)
    groups = []
    while todo:
        ids = [todo.pop()]
        for k in ids:
            for a, b in zip(f[k], np.roll(f[k], -1), strict=True):
                for j in around[tuple(sorted((a, b)))]:
                    if j in todo:
                        todo.remove(j)
                        ids.append(j)
        groups.append(f[ids])
    return groups


def rim(patch):
    edges = Counter(
        (a, b) for tri in patch for a, b in zip(tri, np.roll(tri, -1), strict=True)
    )
    if any(n != 1 for n in edges.values()):
        raise ValueError("Nonmanifold oriented patch")
    boundary = frozenset((a, b) for a, b in edges if (b, a) not in edges)
    if (
        not boundary
        or len({a for a, b in boundary}) != len(boundary)
        or {a for a, b in boundary} != {b for a, b in boundary}
    ):
        raise ValueError("Invalid patch boundary")
    return boundary


def weights(points, x, faces):
    ds, ids, foot = igl.point_mesh_squared_distance(
        np.ascontiguousarray(points),
        np.ascontiguousarray(x),
        np.ascontiguousarray(faces, dtype=np.int64),
    )
    if np.sqrt(ds.max()) > TOL_CM:
        raise ValueError("Local triangulations do not cover the same material")
    tris = faces[ids]
    a, b, c = x[tris].transpose(1, 0, 2)
    u, v, w = b - a, c - a, foot - a
    dot = lambda p, q: np.einsum("ij,ij->i", p, q)
    A, B, C = dot(u, u), dot(u, v), dot(v, v)
    D, E = dot(u, w), dot(v, w)
    denom = A * C - B * B
    if denom.min() < 1e-16:
        raise ValueError("Degenerate projected facet")
    t = (C * D - B * E) / denom
    s = (A * E - B * D) / denom
    bary = np.column_stack((1 - t - s, t, s))
    if bary.min() < -1e-8 or bary.max() > 1 + 1e-8:
        raise ValueError("Point outside restricted triangle")
    return tris, bary, float(10 * np.sqrt(ds.max()))


def transfer(old, fo, pose, new, fn):
    d, near = cKDTree(new).query(old, k=2)
    hit = (d[:, 0] <= TOL_CM) & (d[:, 1] > TOL_CM)
    imap = np.full(len(old), -1)
    imap[hit] = near[hit, 0]
    if len(set(imap[hit])) != hit.sum():
        raise ValueError("Ambiguous exact anchor")
    lookup = {keyed(f): i for i, f in enumerate(fn)}
    if len(lookup) != len(fn):
        raise ValueError("Duplicate native triangles")
    same_old = set()
    same_new = set()
    for i, tri in enumerate(fo):
        k = keyed(imap[tri])
        if min(k) >= 0 and k in lookup:
            same_old.add(i)
            same_new.add(lookup[k])
    perm = changed_components(fo, same_old)
    target = changed_components(fn, same_new)
    src = {}
    for faces in perm:
        key = frozenset((imap[a], imap[b]) for a, b in rim(faces))
        if any(min(e) < 0 for e in key) or key in src:
            raise ValueError("Unmatched material patch boundary")
        src[key] = faces
    dest = np.full_like(new, np.nan)
    dest[imap[hit]] = pose[hit]
    residual = []
    backerr = []
    biggest_plane = 0.0
    audit = []
    for faces in target:
        key = rim(faces)
        if key not in src:
            raise ValueError("Different oriented patch boundaries")
        oldfaces = src.pop(key)
        v = np.unique(faces)
        ov = np.unique(oldfaces)
        cloud = np.vstack((new[v], old[ov]))
        origin = cloud.mean(axis=0)
        _, _, vt = np.linalg.svd(cloud - origin, full_matrices=False)
        off = float(abs((cloud - origin) @ vt[-1]).max())
        biggest_plane = max(biggest_plane, off)
        if off > TOL_CM:
            raise ValueError(f"Changed patch not planar: {off * 10:.5f} mm")
        for ver, fac in ((old, oldfaces), (new, faces)):
            a, b, c = ver[fac].transpose(1, 0, 2)
            dirs = np.cross(b - a, c - a) @ vt[-1]
            if min(abs(dirs)) < 1.0e-10 or dirs.min() < 0 < dirs.max():
                raise ValueError("Folded or degenerate material patch")
        tri, w, err = weights(new[v], old, oldfaces)
        residual.append(err)
        missing = ~np.isfinite(dest[v, 0])
        dest[v[missing]] = np.einsum("ij,ijk->ik", w[missing], pose[tri[missing]])
        tri, w, err = weights(old[ov], new, faces)
        residual.append(err)
        back = np.einsum("ij,ijk->ik", w, dest[tri])
        loss = 10 * np.linalg.norm(back - pose[ov], axis=1)
        backerr.extend(loss.tolist())
        audit.append(
            {
                "old_faces": len(oldfaces),
                "new_faces": len(faces),
                "boundary_edges": len(key),
                "interpolated": int(missing.sum()),
                "roundtrip_max_mm": float(loss.max()),
            }
        )
    if src or not np.isfinite(dest).all():
        raise ValueError("Incomplete retriangulation map")
    if not backerr:
        raise ValueError("No changed patches")
    return dest, {
        "anchors": int(hit.sum()),
        "interpolated_vertices": int(len(new) - hit.sum()),
        "unchanged_faces": len(same_old),
        "patch_count": len(target),
        "max_plane_deviation_mm": 10 * biggest_plane,
        "max_rest_projection_mm": max(residual),
        "roundtrip_pose_max_mm": max(backerr),
        "roundtrip_pose_p95_mm": float(np.quantile(backerr, 0.95)),
        "patches": audit,
    }

"""Read editable material components retained by a seam-split mesh export."""

from itertools import islice

import networkx as nx
import numpy as np
from rank_sleeve_repairs_by_material_area import NAMES
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def welded(v, f):
    w, inv = np.unique(v, axis=0, return_inverse=True)
    return w, inv.ravel()[f]


def components(v, f):
    rows, cols = f.T[[0, 1, 2]].ravel(), f.T[[1, 2, 0]].ravel()
    adjacency = coo_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(len(v), len(v))
    ).tocsr()
    _, groups = connected_components(adjacency, directed=False)
    _, ids = np.unique(groups[f[:, 0]], return_inverse=True)
    return ids.ravel()


def material_ids(mesh, f):
    ids = {tuple(sorted(face)): i for i, face in enumerate(f)}
    groups = np.full(len(f), -1)
    keys = sorted(mesh.panels)
    for j, key in enumerate(keys):
        patch = mesh.panels[key]
        for face in patch.panel_faces:
            hit = ids.get(tuple(sorted(mesh._get_glob_ids(patch, face))))
            if hit is None or groups[hit] != -1:
                return None, None
            groups[hit] = j
    if np.any(groups < 0) or len(np.unique(groups)) != len(keys):
        return None, None
    return groups, np.array([NAMES.index(k) if k in NAMES else -1 for k in keys])


def material_graph(f, groups):
    out = nx.Graph()
    out.add_nodes_from(map(int, np.unique(groups)))
    e = np.sort(f[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2), axis=1)
    owners = np.repeat(groups, 3)
    order = np.lexsort((owners, e[:, 1], e[:, 0]))
    e = e[order]
    owners = owners[order]
    where = np.flatnonzero(
        np.all(e[1:] == e[:-1], axis=1) & (owners[1:] != owners[:-1])
    )
    out.add_edges_from((int(owners[k]), int(owners[k + 1])) for k in where)
    return out


def centers(v, f, groups):
    tri = v[f]
    weight = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    m = np.bincount(groups, weights=weight)
    xyz = tri.mean(axis=1)
    return np.column_stack(
        [np.bincount(groups, weights=weight * x) / m for x in xyz.T]
    ), weight


def transfer_parts(mesh, vs, fs, labels, vt, ft, fw, *, controls=False):
    ids = components(vt, ft)
    target, mass = centers(vt, ft, ids)
    nearest = labels[cKDTree(vs[fs].mean(axis=1)).query(vt[ft].mean(axis=1))[1]]
    votes = np.array(
        [np.bincount(ids, weights=mass * (nearest == j)) for j in (-1, 0, 1, 2, 3)]
    )
    parts = {
        "component_vote_mesh": votes.argmax(axis=0)[ids] - 1,
        "component_graph_mesh": np.full(len(ft), -1),
    }
    if controls:
        for m in ("component_centers_mesh", "component_topology_mesh"):
            parts[m] = np.full(len(ft), -1)
    src, sem = material_ids(mesh, fs)
    details = {"export_parts": len(target), "template_parts": None, "isomorphisms": 0}
    if src is None:
        return parts, details
    source, _ = centers(vs, fs, src)
    details["template_parts"] = len(source)
    if len(source) != len(target):
        return parts, details
    if controls:
        targets, assignment = linear_sum_assignment(cdist(target, source))
        parts["component_centers_mesh"] = sem[assignment[np.argsort(targets)]][ids]
    agreed = None
    consistent = True
    g, h = material_graph(fs, src), material_graph(fw, ids)
    matcher = nx.algorithms.isomorphism.GraphMatcher(h, g)
    best = float("inf")
    best_labels = None
    for n, mapping in enumerate(islice(matcher.isomorphisms_iter(), 1025), 1):
        details["isomorphisms"] = n
        if n > 1024:
            return parts, details
        order = np.array([mapping[i] for i in range(len(target))])
        if agreed is None:
            agreed = sem[order]
        elif not np.array_equal(agreed, sem[order]):
            consistent = False
        cost = float(np.linalg.norm(source[order] - target, axis=1).sum())
        if cost < best - 1e-9:
            best, best_labels = cost, sem[order]
        elif (
            abs(cost - best) <= 1e-9
            and best_labels is not None
            and not np.array_equal(best_labels, sem[order])
        ):
            best_labels = None
    if controls and consistent and agreed is not None:
        parts["component_topology_mesh"] = agreed[ids]
    if best_labels is not None:
        parts["component_graph_mesh"] = best_labels[ids]
    return parts, details

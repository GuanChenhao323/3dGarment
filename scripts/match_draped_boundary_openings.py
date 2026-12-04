"""Match positions on two cloth meshes by distance to their visible boundary loops."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def graph_and_openings(v, f):
    pairs = np.sort(f[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2), axis=1)
    edges, counts = np.unique(pairs, axis=0, return_counts=True)
    i, j = edges.T
    lengths = np.linalg.norm(v[i] - v[j], axis=1)
    graph = coo_matrix((lengths, (i, j)), shape=(len(v), len(v))).tocsr()
    graph = graph + graph.T
    ix = counts == 1
    if not ix.any():
        return graph, []
    border = edges[ix]
    ids, inv = np.unique(border, return_inverse=True)
    loc = inv.reshape(-1, 2)
    g = coo_matrix(
        (np.ones(len(loc)), (loc[:, 0], loc[:, 1])), shape=(len(ids), len(ids))
    ).tocsr()
    _, groups = connected_components(g, directed=False)
    loops = []
    for group in np.unique(groups):
        use = groups[loc[:, 0]] == group
        local = loc[use]
        members = ids[groups == group]
        if len(members) < 3 or not np.all(np.unique(local, return_counts=True)[1] == 2):
            continue
        w = lengths[ix][use]
        mass = float(w.sum())
        if mass <= 0:
            continue
        center = np.average(v[border[use]].mean(axis=1), axis=0, weights=w)
        loops.append((mass, center, members))
    loops.sort(key=lambda x: -x[0])
    return graph, [x for x in loops[:8] if x[0] >= 0.03 * loops[0][0]]


def fields(v, f, graph, loops, diam):
    cols = []
    for _, _, ids in loops:
        for starts in (ids, ids[[np.argmax(v[ids, 2])]], ids[[np.argmin(v[ids, 2])]]):
            dist = dijkstra(graph, directed=False, indices=starts, min_only=True)
            dist = np.minimum(dist, 4 * diam)
            cols.append(dist[f].mean(axis=1))
    return np.column_stack(cols) / np.sqrt(len(cols))


def transfer(vs, fs, labels, vt, ft):
    src = vs[fs].mean(axis=1)
    tgt = vt[ft].mean(axis=1)
    choices = {"centroid_mesh": labels[cKDTree(src).query(tgt)[1]]}
    gs, ls = graph_and_openings(vs, fs)
    gt, lt = graph_and_openings(vt, ft)
    m = len(ls)
    n = len(lt)
    if not m or not n:
        for name in ("opening_mesh", "opening_xyz_mesh"):
            choices[name] = np.full(len(ft), -1)
        return choices, m, n
    diam = float(np.linalg.norm(np.ptp(np.vstack((vs, vt)), axis=0)))
    cost = cdist(np.array([x[1] for x in ls]), np.array([x[1] for x in lt])) / diam
    cost += np.abs(
        np.log(
            np.array([x[0] for x in ls])[:, None]
            / np.array([x[0] for x in lt])[None, :]
        )
    )
    si, ti = linear_sum_assignment(cost)
    a = fields(vs, fs, gs, [ls[i] for i in si], diam)
    b = fields(vt, ft, gt, [lt[i] for i in ti], diam)
    for name, source, target in (
        ("opening_mesh", a, b),
        ("opening_xyz_mesh", np.column_stack((a, src)), np.column_stack((b, tgt))),
    ):
        choices[name] = labels[cKDTree(source).query(target)[1]]
    return choices, m, n

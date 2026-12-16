import math
import operator
from itertools import combinations

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment


def reduce_graph(graph, names):
    """Each block is invariant under every permutation of its members."""
    if len(set(names)) != len(names) or set(names) != set(graph):
        raise ValueError("Wrong roster")
    weights = nx.to_numpy_array(graph, nodelist=names, weight=None, dtype=int)
    n = len(names)
    groups = []
    for i in range(n):
        for group in groups:
            j = group[0]
            if weights[i, i] == weights[j, j] and all(
                weights[i, k] == weights[j, k] for k in range(n) if k not in (i, j)
            ):
                group.append(i)
                break
        else:
            groups.append([i])
    reduced = nx.Graph()
    for u, g in enumerate(groups):
        i = g[0]
        inner = weights[i, g[1]] if len(g) > 1 else 0
        if any(weights[j, j] != weights[i, i] for j in g) or any(
            weights[j, k] != inner for j, k in combinations(g, 2)
        ):
            raise ValueError("Nonuniform block")
        reduced.add_node(u, size=len(g), loops=int(weights[i, i]), inner=int(inner))
    for u, v in combinations(range(len(groups)), 2):
        a = weights[np.ix_(groups[u], groups[v])]
        if not np.all(a == a[0, 0]):
            raise ValueError("Nonuniform bundle")
        if a[0, 0]:
            reduced.add_edge(u, v, count=int(a[0, 0]))
    return reduced, groups


def factor(left, names, right, targets):
    l, a = reduce_graph(left, names)
    r, b = reduce_graph(right, targets)
    iso = nx.algorithms.isomorphism.GraphMatcher(
        l, r, node_match=operator.eq, edge_match=operator.eq
    )
    maps = np.asarray(
        [[m[i] for i in range(len(a))] for m in iso.isomorphisms_iter()], dtype=int
    )
    if not len(maps):
        raise ValueError("No incidence-preserving map")
    multiplicity = math.prod(math.factorial(len(g)) for g in a)
    return a, b, maps, len(maps) * multiplicity


def minimum(c, plan):
    a, b, maps, _ = plan
    score = np.zeros(len(maps))
    for i, rows in enumerate(a):
        lookup = np.zeros(len(b))
        for j in np.unique(maps[:, i]):
            sub = c[np.ix_(rows, b[j])]
            lookup[j] = sub[linear_sum_assignment(sub)].sum()
        score += lookup[maps[:, i]]
    return float(score.min())

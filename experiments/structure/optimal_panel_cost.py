"""Integer Hungarian assignment with a dual certificate for every exact optimum."""

from scipy.optimize import linear_sum_assignment


def minimum(cost):
    n = len(cost)
    if (
        not n
        or any(len(row) != n for row in cost)
        or any(type(v) is not int or v < 0 for row in cost for v in row)
    ):
        raise ValueError("Expected square nonnegative integer costs")
    u, v, p, way = ([0] * (n + 1) for _ in range(4))
    for i in range(1, n + 1):
        p[0] = i
        j = 0
        used = set()
        dist = {}
        while p[j]:
            used.add(j)
            r = p[j]
            for k, x in enumerate(cost[r - 1], 1):
                if k in used:
                    continue
                d = x - u[r] - v[k]
                if k not in dist or d < dist[k]:
                    dist[k] = d
                    way[k] = j
            best = min(dist, key=dist.get)
            shift = dist.pop(best)
            for k in used:
                u[p[k]] += shift
                v[k] -= shift
            for k in dist:
                dist[k] -= shift
            j = best
        while j:
            p[j] = p[way[j]]
            j = way[j]
    value = sum(cost[r - 1][j] for j, r in enumerate(p[1:]))
    slack = [
        [x - u[i] - v[j] for j, x in enumerate(row, 1)] for i, row in enumerate(cost, 1)
    ]
    if (
        min(map(min, slack)) < 0
        or sum(u[1:]) + sum(v[1:]) != value
        or sorted(p[1:]) != list(range(1, n + 1))
    ):
        raise ArithmeticError("Assignment certificate rejected")
    return value, slack


def panel_cost(matrix):
    pairs = [[float(z).as_integer_ratio() for z in row] for row in matrix]
    denom = max(b for row in pairs for _, b in row)
    data = [[a * (denom // b) for a, b in row] for row in pairs]
    value, slack = minimum(data)
    prod = sum(data[i][j] for i, j in zip(*linear_sum_assignment(matrix), strict=True))
    if prod < value:
        raise ArithmeticError("Better assignment than certificate")
    return denom, slack, prod - value


def possible(cost):
    """None forbids a component pairing. Return excess in exact integer units."""
    limit = 1 + sum(max((v for v in row if v is not None), default=0) for row in cost)
    best, _ = minimum([[limit if x is None else x for x in row] for row in cost])
    return best if best < limit else None

"""Direct nonlinear seam fitting on a box in diagonal displacement coordinates."""

import numpy as np
from scipy.optimize import least_squares
from shared_lengths import slopes

from experiments.structure import flexible_controls as flex

XY = np.array([[0.5, 0.5], [0.5, -0.5]])


class System:
    def __init__(self, p, ops):
        vertices, controls = flex.indices(p)
        n = len(vertices) + len(controls)
        parents = list(range(n))

        def root(i):
            while parents[i] != i:
                i = parents[i]
            return i

        edges = {}
        for name, panel in p.panels.items():
            for j, (a, b) in enumerate(panel.endpoints):
                e = panel.edges[j]
                ids = [
                    vertices[name, a],
                    *[controls[name, j, k] for k in range(1, len(e.pts) - 1)],
                    vertices[name, b],
                ]
                fixed = flex.turn.anchored(e)
                if fixed:
                    for i in ids[1:]:
                        parents[root(i)] = root(ids[0])
                edges[name, j] = (e, ids, fixed)
        active = sorted({tuple(v) for op in ops for v in op[1:3]})
        free = sorted({root(i) for k in active if not edges[k][2] for i in edges[k][1]})
        self.size = 2 * len(free)
        index = {j: i for i, j in enumerate(free)}
        self.keys = np.array([index.get(root(i), len(free)) for i in range(n)])
        self.edges = []
        for k in active:
            e, ids, fixed = edges[k]
            self.edges.append((np.array(e.pts), e.copy(), self.keys[ids], fixed))
        self.C = np.zeros((2 * len(ops), len(active)))
        for i, op in enumerate(ops):
            a, b = (active.index(tuple(v)) for v in op[1:3])
            lo, hi = slopes(op)
            self.C[2 * i, [a, b]] = lo, -1.0
            self.C[2 * i + 1, [a, b]] = -hi, 1.0

    def shifts(self, x):
        return np.vstack((x.reshape(-1, 2) @ XY, [0.0, 0.0]))

    def measure(self, x):
        u = self.shifts(x)
        length = np.zeros(len(self.edges))
        jac = np.zeros((len(length), self.size // 2 + 1, 2))
        for i, (pts, e, ids, fixed) in enumerate(self.edges):
            if not fixed:
                for v, w in zip(e.pts, pts + u[ids], strict=True):
                    v[:] = w
                np.add.at(jac[i], ids, np.asarray(e.length_grad()) @ XY)
            length[i] = e.length()
        g = self.C @ length - flex.turn.TOL
        return g.clip(min=0), (g > 0)[:, None] * (
            self.C @ jac[:, :-1].reshape(len(length), self.size)
        )


def solve(p, ops):
    s = System(p, ops)
    x = np.zeros(s.size)
    n = 0
    if s.size:

        def fun(t):
            return s.measure(t)[0]

        def jac(t):
            return s.measure(t)[1]

        ans = least_squares(
            fun,
            x,
            jac=jac,
            bounds=(-10.0, 10.0),
            max_nfev=100,
            method="trf",
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
        )
        x = ans.x
        n = ans.nfev
    move = s.shifts(x)[s.keys]
    return {"motion": move.tolist(), "nfev": n, "max": float(s.measure(x)[0].max())}

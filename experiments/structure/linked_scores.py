"""Draw matched slot scores with empirical across-panel correlations."""

import numpy as np
from scipy.sparse import csr_matrix


class Linked:
    def __init__(self, labels, groups):
        n, m = labels.shape
        if (
            n < 2
            or labels.min() < 0
            or labels.max() >= len(groups)
            or not np.all(groups[labels] == np.arange(m))
        ):
            raise ValueError("Expected one option per slot")
        self.groups = groups
        self.x = csr_matrix(
            (np.ones(n * m), (labels.ravel(), np.repeat(np.arange(n), m))),
            shape=(len(groups), n),
        )
        count = self.x.getnnz(axis=1)
        d = np.sqrt(count * (1 - count / n))
        self.scale = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0)

    def mix(self, g):
        if not np.isfinite(g).all():
            raise ValueError("Nonfinite draw")
        return (self.x @ (g - g.mean(axis=0))).T * self.scale

    def sample(self, i):
        rng = np.random.default_rng([352, i])
        linked = self.mix(rng.standard_normal((self.x.shape[1], 3)))
        order = rng.permuted(
            np.broadcast_to(np.arange(3)[:, None], (3, int(self.groups.max()) + 1)),
            axis=0,
        )
        permuted = np.take_along_axis(linked, order[:, self.groups], axis=0)
        return {"ranked": np.zeros_like(linked), "linked": linked, "permuted": permuted}

"""Training bounds for a single shared L1 movement budget at each drawn vertex."""

import torch

WIDTH = 12.0
RADIUS = 10.0


def system(xy, idx, length, label):
    """Return b and four sparse vertex incidences per inequality in diagonal coordinates."""
    n = len(label)
    role = label[:, 0].long()
    flip = (role == 2) | (role == 4)
    ratio = torch.where(role == 0, 1.0, label[:, 1].exp())
    left = torch.stack((1 / ratio, -torch.where(role >= 3, 1 / ratio, 1.0)), 1)
    right = left.new_tensor([-1.0, 1.0]).expand_as(left)
    sides = torch.stack((left, right), 2)
    sides = torch.where(flip[:, None, None], sides.flip(2), sides)
    d = xy.detach()[idx[:, 1]] - xy.detach()[idx[:, 0]]
    span = d.abs().sum(1)
    keep = span.view(n, 2).amin(1) >= 1e-6
    sides = sides * keep[:, None, None]
    b = (sides * length[:, None, :]).sum(2).flatten() - 3.0
    x, y = d.sign().unbind(1)
    diag = torch.stack((x + y, x - y), 1) * 0.5
    edge = diag * (length.detach().reshape(-1) / span.clamp_min(1e-6))[:, None]
    inc = torch.stack((-edge, edge), 1).view(n, 2, 2, 2)
    coeff = (sides[:, :, :, None, None] * inc[:, None]).reshape(2 * n, 4, 2)
    ids = idx.reshape(n, 4).repeat_interleave(2, 0)
    return b, coeff, ids, keep


def scatter(ids, v, n):
    return v.new_zeros((n, v.shape[-1])).index_add_(
        0, ids.flatten(), v.reshape(-1, v.shape[-1])
    )


@torch.no_grad()
def candidates(b, coeff, ids, rows, vertices, n):
    """Independent optimum and best shared dual certificate per garment."""

    def total(i, z):
        return z.new_zeros(n).index_add_(0, i, z)

    def adj(w):
        return scatter(ids, coeff * w[:, None, None], len(vertices))

    def dual(w):
        cost = total(vertices, adj(w).abs().sum(1))
        return total(rows, w * (b - 0.5 * w)) - RADIUS * cost

    abs_a = coeff.abs()
    size = abs_a.sum((1, 2))
    single = (b - RADIUS * size).clamp(0, WIDTH)
    lower = total(rows, single * (b - RADIUS * size - 0.5 * single))
    best = single
    values = dual(best)
    diag = scatter(ids, abs_a * size[:, None, None], len(vertices))
    u = torch.zeros_like(diag)
    for _ in range(16):
        w = (b + (coeff * u[ids]).sum((1, 2))).clamp(0, WIDTH)
        score = dual(w)
        better = score > values
        best = torch.where(better[rows], w, best)
        values = torch.maximum(values, score)
        u = (u - adj(w) / diag.clamp_min(1e-12)).clamp(-RADIUS, RADIUS)
    if not torch.isfinite(values).all() or (values < lower - 1e-4 * (lower + 1)).any():
        raise ValueError("Dual bound failed")
    return lower, values, single, best


def losses(xy, idx, size, label, shapes):
    b, coeff, ids, keep = system(xy, idx, size, label)
    sizes = torch.tensor(shapes, dtype=torch.long)
    group = torch.arange(len(shapes))
    vertices = group.repeat_interleave(sizes[:, 0])
    rows = group.repeat_interleave(2 * sizes[:, 1])
    if len(vertices) != len(xy) or not torch.equal(
        vertices[ids], rows[:, None].expand_as(ids)
    ):
        raise ValueError("Cross-design address")
    lower, upper, w, z = candidates(b, coeff, ids, rows, vertices, len(group))

    def objective(y, t):
        # Treat the estimated motion coefficients and the chosen dual variables as fixed.
        return (y.sum() + (t * (b - b.detach())).sum()) / (
            WIDTH * 120 * max(1, len(label))
        )

    stats = torch.stack(
        ((upper > lower + 1e-3).sum(), (~keep).sum(), ((z - w).abs() > 1e-5).sum())
    )
    return {"independent": objective(lower, w), "shared": objective(upper, z)}, stats

"""Differentiable sampled contour losses with exact sewing-incidence assignments."""

import networkx as nx
import numpy as np
import torch
from factor_panel_matches import factor
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

INTERVALS = 32
SAMPLES = 64
TIE = 1e-5


def profile(xy, nxt, kind, controls):
    """32 samples per edge including the start and excluding the end."""
    t = xy.new_tensor(np.arange(INTERVALS) / INTERVALS)[None, :, None]
    delta = xy[nxt] - xy
    output = delta[:, None] * t
    for code in (1, 2, 3):
        mask = kind == code
        if not mask.any():
            continue
        u = controls[mask, None, :2]
        d = delta[mask, None]
        if code == 1:
            result = t * d + 2 * t * (1 - t) * u
        elif code == 2:
            v = controls[mask, None, 2:4]
            result = t.square() * (3 - 2 * t) * d + 3 * (1 - t) * t * (
                (1 - t) * u + t * v
            )
        else:
            # A positive sagitta goes to the right of travel, also for major arcs.
            s = u[:, :, :1]
            q = s.abs().clamp_min(1e-7)
            h = d.norm(dim=2, keepdim=True) / 2
            e = d / (2 * h).clamp_min(1e-7)
            r = torch.cat((e[:, :, 1:], -e[:, :, :1]), 2)
            angle = 2 * torch.atan2(q, h) * (2 * t - 1)
            radius = (q.square() + h.square()) / (2 * q)
            along = h + radius * angle.sin()
            bulge = q - 2 * radius * (angle / 2).sin().square()
            result = torch.where(
                (s.abs() < 1e-7) | (h < 1e-7), t * d, e * along + r * bulge * s.sign()
            )
        output[mask] = result
    return output + xy[:, None]


def sample(xy, top, kind, controls):
    panel, nxt, _, sizes = top
    if (
        (kind < 0).any()
        or (kind > 3).any()
        or len(kind) != len(xy)
        or len(controls) != len(xy)
    ):
        raise ValueError("Bad curve stream")
    # Sum lengths in double precision to isolate small panels in long batches.
    pts = profile(xy.double(), nxt, kind, controls.double())
    starts = pts.flatten(0, 1)
    ends = torch.cat((pts[:, 1:], xy[nxt, None].double()), 1).flatten(0, 1)
    step = ends - starts
    length = step.norm(dim=1)
    cross = starts[:, 0] * ends[:, 1] - starts[:, 1] * ends[:, 0]
    moments = torch.cat((cross[:, None], cross[:, None] * (starts + ends)), 1)
    moments = moments.reshape(len(panel), INTERVALS, 3).sum(1)
    summed = moments.new_zeros((len(sizes), 3)).index_add_(0, panel, moments)
    twice_area = summed[:, :1]
    flat = twice_area.abs() < 2e-9
    centroid = summed[:, 1:] / (3 * twice_area.masked_fill(flat, 1))
    if flat.any():
        avg = (
            pts.new_zeros((len(sizes), 2)).index_add_(0, panel, pts.mean(1))
            / sizes[:, None]
        )
        centroid = torch.where(flat, avg, centroid)
    offsets = torch.cat((sizes.new_zeros(1), sizes.cumsum(0))) * INTERVALS
    cumulative = torch.cat((length.new_zeros(1), length.cumsum(0)))
    bounds = cumulative[offsets]
    phase = torch.arange(SAMPLES, dtype=starts.dtype) / SAMPLES
    target = bounds[:-1, None] + phase * bounds.diff()[:, None]
    edge = torch.searchsorted(cumulative.detach(), target.detach(), right=True) - 1
    edge = edge.maximum(offsets[:-1, None]).minimum(offsets[1:, None] - 1)
    fraction = (target - cumulative[edge]) / length[edge].clamp_min(1e-10)
    samples = starts[edge] + step[edge] * fraction[:, :, None] - centroid[:, None]
    if not torch.isfinite(samples).all():
        raise ValueError("Nonfinite panel samples")
    return samples.to(xy.dtype)


def structure(counts, idx):
    """Canonicalize order within a stitch and retain loops and multiplicities."""
    names = np.repeat(np.arange(len(counts)), counts)
    pairs = names[idx[:, 0].numpy()].reshape(-1, 2)
    return len(counts), tuple(sorted(map(tuple, np.sort(pairs, axis=1).tolist())))


def choices(key):
    n, links = key
    g = nx.MultiGraph()
    g.add_nodes_from(range(n))
    g.add_edges_from(links)
    a, b, maps, _ = factor(g, list(g), g, list(g))
    if a != b:
        raise ValueError("Different partitions")
    # Precompile singleton choices. Only nontrivial blocks need local assignment.
    simple = [i for i, x in enumerate(a) if len(x) == 1]
    singleton = np.asarray([x[0] for x in a])
    parts = [
        (i, np.array(x), np.unique(maps[:, i])) for i, x in enumerate(a) if len(x) > 1
    ]
    return n, a, maps, singleton[simple], singleton[maps[:, simple]], parts


def best(cost, plan):
    n, a, maps, rows, cols, parts = plan
    if cost.shape != (n, n) or not np.isfinite(cost).all():
        raise ValueError("Assignment cost")
    totals = cost[rows, cols].sum(1, dtype=np.float64)
    blocks = {}
    for i, src, partners in parts:
        lookup = np.zeros(len(a))
        for j in partners:
            dest = np.asarray(a[j])
            _, ix = linear_sum_assignment(cost[np.ix_(src, dest)])
            blocks[i, j] = dest[ix]
            lookup[j] = cost[src, dest[ix]].sum(dtype=np.float64)
        totals += lookup[maps[:, i]]
    win = int(totals.argmin())
    order = np.empty(n, dtype=int)
    order[rows] = cols[win]
    for i, src, _ in parts:
        order[src] = blocks[i, maps[win, i]]
    return order


def costs(x, y):
    n, p, _ = x.shape
    # No derivatives through discrete assignment choices.
    d = cdist(x.reshape(-1, 2), y.reshape(-1, 2)).reshape(n, p, n, p)
    return (d.min(3).mean(1) + d.min(1).mean(2)) * 0.5


def select(x, y, plans):
    compatible = []
    unconstrained = []
    pos = 0
    active = 0
    total = 0.0
    for plan in plans:
        n = plan[0]
        c = costs(x[pos : pos + n], y[pos : pos + n])
        _, un = linear_sum_assignment(c)
        good = best(c, plan)
        excess = (c[np.arange(n), good] - c[np.arange(n), un]).sum()
        if excess < -TIE:
            raise ValueError("Invalid assignment gap")
        if excess > TIE:
            changed = np.where(good != un)[0]
            compatible.extend(zip(changed + pos, good[changed] + pos, strict=True))
            unconstrained.extend(zip(changed + pos, un[changed] + pos, strict=True))
            active += 1
            total += excess
        pos += n
    if pos != len(x) or x.shape != y.shape:
        raise ValueError("Wrong panel count")
    return compatible, unconstrained, active, total


def chamfer(x, y):
    with torch.no_grad():
        d = torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist")
        forward = d.argmin(2)
        reverse = d.argmin(1)
        batch = torch.arange(len(x))[:, None]
    return (
        (x - y[batch, forward]).norm(dim=2).mean(1)
        + (y - x[batch, reverse]).norm(dim=2).mean(1)
    ) / 2


def auxiliary(x, y, plans):
    # SciPy selects assignments in double precision. Subtracting two large
    # single-precision distances can erase a small but real assignment gap.
    diag = chamfer(x.double(), y.double()).mean().to(x.dtype)
    if plans is None:
        return diag, x.new_zeros(()), 0
    good, bad, active, total = select(x.detach().numpy(), y.detach().numpy(), plans)
    if not good:
        return diag, diag * 0, 0
    i, j = torch.as_tensor(np.array(good + bad)).T
    c, d = chamfer(x[i].double(), y[j].double()).chunk(2)
    excess = (c - d).sum()
    if not torch.isfinite(excess) or abs(excess.detach().item() - total) > 1e-4 * len(
        good
    ):
        raise ValueError(f"Differentiable cost mismatch {excess.item()} vs {total}")
    return diag, (excess / len(x)).to(x.dtype), active

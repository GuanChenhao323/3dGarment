"""Allow both endpoints to turn around intact neighboring edges, only after a failed first attempt."""

from collections import defaultdict
from copy import deepcopy
from itertools import pairwise

import numpy as np
from action_lookup import addresses
from guard_cut_geometry import failures
from predict_stitch_program import digest, read
from shorten_one_edge import intersections, transform

from sewable.core.geometry import Arc
from sewable.core.pattern import Pattern

LABELS = ("program", "geometry")


def neighbor(panel, k, v):
    choices = [
        (i, t[1] if t[0] == v else t[0])
        for i, t in enumerate(panel.endpoints)
        if i != k and v in t
    ]
    return choices[0] if len(choices) == 1 else (None, None)


def translate_rotate(edge, a, b, x, y):
    # Apply a direct similarity about a, then translate a to x.
    bound = transform(edge, a, b, a + (y - x))
    if not np.isfinite(bound):
        return bound
    shift = x - a
    edge.pts = [v + shift for v in edge.pts]
    if isinstance(edge, Arc):
        return bound + float(np.linalg.norm(shift))
    return 0.0


def fallback(panel, k, delta):
    target = panel.edges[k]
    want = target.length() - delta
    chord = target.chord() * want / target.length()
    for u, v in (panel.endpoints[k], panel.endpoints[k][::-1]):
        i, lo = neighbor(panel, k, u)
        j, hi = neighbor(panel, k, v)
        if None in (i, j) or i == j or {lo, hi} & {u, v}:
            continue
        a, b, c, d = panel.vertices[[u, v, lo, hi]]
        lengths = [panel.edges[n].length() for n in (i, k, j)]
        grid = sorted({delta / 2, 2.5, 5.0, 7.5, 10.0})
        for dist in grid:
            for x in intersections(c, a, panel.edges[i].chord(), dist):
                for y in intersections(x, d, chord, panel.edges[j].chord()):
                    if np.linalg.norm(y - b) > 10 + 1e-8:
                        continue
                    e, f, g = [panel.edges[n].copy() for n in (i, k, j)]
                    bound = max(
                        transform(e, c, a, x),
                        transform(g, d, b, y),
                        translate_rotate(f, a, b, x, y),
                        float(
                            np.linalg.norm(
                                np.array(f.pts) - np.array(target.pts), axis=1
                            ).max()
                        ),
                    )
                    if not bound <= 10 + 1e-8:
                        continue
                    if any(
                        abs(actual - expected) > 1e-6
                        for actual, expected in zip(
                            (e.length(), f.length(), g.length()),
                            (lengths[0], want, lengths[2]),
                            strict=True,
                        )
                    ):
                        continue
                    yield float(bound), u, v, x, y, i, j, e, f, g


def relax(p, target, delta):
    name, k = target
    src = p.panels[name]
    for motion, u, v, x, y, i, j, e, f, g in sorted(
        fallback(src, k, delta), key=lambda t: t[:3]
    ):
        piece = deepcopy(src)
        piece.vertices[[u, v]] = [x, y]
        piece.edges[i], piece.edges[k], piece.edges[j] = e, f, g
        piece.sync_edges()
        q = Pattern(p.name, {**p.panels, name: piece}, p.stitches)
        if failures(q, {name}):
            continue
        if any(
            abs(r.length() - s.length() - (delta if m == k else 0)) > 1e-6
            for m, (r, s) in enumerate(zip(src.edges, piece.edges, strict=True))
        ):
            raise ValueError("Neighbor length drift")
        return q, {
            "motion": motion,
            "vertices": [int(u), int(v)],
            "xy": [x.tolist(), y.tolist()],
        }
    return None, {}


def training(data):
    meta = read(data / "protocol.json")
    if meta["pilot"] or any(
        meta["files"][f] != digest(data / f)
        for f in ("shapes.npz", "program.npy", "geometry.npy")
    ):
        raise ValueError("Training partition changed")
    with np.load(data / "shapes.npz", allow_pickle=False) as blob:
        t = blob["steps"][:, 0]
        offsets = blob["offsets"]
    targets = [np.load(data / (m + ".npy"), allow_pickle=False) for m in LABELS]
    if (
        len(offsets) != 10001
        or offsets[0] != 0
        or offsets[-1] != len(t)
        or any(len(y) != len(t) for y in targets)
    ):
        raise ValueError("Incorrect number of samples")
    exact, local = defaultdict(list), defaultdict(list)
    for a, b in pairwise(offsets):
        key, _, slots = addresses(t[a:b].tolist())
        for pos, side, ctx in slots:
            item = []
            for y in targets:
                k, value = y[a + pos]
                if k not in range(5):
                    raise ValueError("Unknown training role")
                item.append((0 if k == 0 else 1 + ((int(k) - 1) ^ side), float(value)))
            exact[key, pos].append(item)
            local[ctx].append(item)
    return exact, local


def votes(items, a, b):
    # Evaluate each training declaration on the proposed pair, including gather votes.
    z = np.array(items, dtype=float).reshape(-1, len(LABELS), 2)
    kinds = z[:, :, 0].astype(int)
    factor = np.exp(z[:, :, 1])
    donor = np.where(kinds % 2, a, b)
    receiver = np.where(kinds % 2, b, a)
    err = np.where(
        kinds == 0,
        abs(a - b),
        np.where(
            kinds >= 3,
            np.abs(donor / factor - receiver),
            np.maximum(donor / factor - receiver, receiver - donor),
        ),
    )
    return {
        "n": len(items),
        **{m: int(v) for m, v in zip(LABELS, (err <= 3).sum(axis=0), strict=True)},
    }


def policies(old, count):
    # Keep every original decision. Gate only proposed new acceptances.
    base = old["original"]
    return {
        "agreement": base or (old["program"] and old["measured4"]),
        **{
            "support_" + m: base
            or int(count["n"] >= 5 and count[m] * 10 >= 9 * count["n"])
            for m in LABELS
        },
    }

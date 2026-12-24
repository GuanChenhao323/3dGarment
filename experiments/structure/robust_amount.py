"""Read continuous sewing amounts from training intervals before independent grading."""

import argparse
import json
from pathlib import Path

import numpy as np
from fit_contour_amounts import addresses, groups, load_fit
from predict_stitch_program import digest, read, record_json
from project_contour_amounts import FIT, choose, pair

from experiments.structure import signed_panel_reach as prev

base = prev.base
reach = prev.reach
STUDY = "robust_amount"
SPEC = Path("docs/robust-amount.md")
ARMS = {"program": "emitted", "geometry": "procedure"}
METHODS = ("contour", "semantic", "protected")


def bounds(t, r, kind, u):
    if kind not in ("ease", "gather") or not np.isfinite(u) or u < 0:
        raise ValueError("Invalid query")
    c = int(kind == "ease")
    floor, ceil = (0.0, 0.5) if c else (1.1, np.inf)
    m = t + c
    span = np.divide(3 * m, r, out=np.full_like(m, np.inf), where=r > 0)
    lo = np.maximum(floor, t - span)
    hi = np.minimum(ceil, t + span)
    safe_lo = lo if c or u <= 3 else np.maximum(lo, m * ((u - 3) / (u - 0.99)))
    safe_hi = np.minimum(hi, m * ((u + 3) / (u + 0.99)) - c)
    if np.any(safe_lo > t) or np.any(safe_hi < t):
        raise ValueError("Lost central target")
    return (lo, hi), (safe_lo, safe_hi)


def votes(grid, interval, w):
    lo, hi = interval
    left = np.searchsorted(grid, lo, "left")
    right = np.searchsorted(grid, hi, "right")
    n = len(grid) + 1
    return np.cumsum(np.bincount(left, w, n) - np.bincount(right, w, n))[:-1]


def best(score, mask):
    peak = np.max(score[mask])
    return mask & (score >= peak - 1e-12 * max(1.0, peak))


def select(rows, kind, d, r, u, old):
    t, x, y = np.asarray(rows, dtype=float).T
    log = -0.5 * (((x - d) / (10 + 0.03 * d)) ** 2 + ((y - r) / (10 + 0.03 * r)) ** 2)
    w = np.exp(log - log.max())
    a, b = bounds(t, y, kind, u)
    events = np.unique(np.concatenate((*a, *b)))
    events = events[np.isfinite(events)]
    grid = np.unique(np.concatenate((t, events, events[:-1] + np.diff(events) * 0.5)))
    sem = best(votes(grid, a, w), np.ones(len(grid), dtype=bool))
    robust = best(votes(grid, b, w), sem)

    def nearest(mask):
        values = grid[mask]
        return float(values[np.argmin(abs(values - old))])

    return nearest(sem), nearest(robust)


def predict(arm, text, item, bank):
    if "invalid" in item:
        return None
    obj = json.loads(text)
    p = base.parse_output(text, arm)[0]
    _, ops = base.reconstruct(p, item["variants"], ARMS[arm])
    old = choose(p, obj, ops, bank)[0]["contour"]
    pins = reach.locked(p)
    lookup = {
        pair(a, b): (tuple(a), spec)
        for (a, b, _), spec in zip(obj["stitches"], addresses(obj), strict=True)
    }
    out = {name: [] for name in METHODS}
    for op in old:
        kind, a, b = op[:3]
        start, spec = lookup.pop(pair(a, b))
        if kind == "seam_equal":
            for dest in out.values():
                dest.append(op)
            continue
        g = next(
            g for g in groups(spec, kind, int(start != tuple(a))) if g in bank.groups
        )
        d, r = [p.edge(tuple(k)).length() for k in (a, b)]
        u = reach.length_interval(
            p.edge(tuple(b)),
            *[0 if k in pins else 10 for k in reach.vertices(p, tuple(b))],
        )[1]
        vals = select(bank.groups[g], kind, d, r, u, op[3])
        for m, v in zip(METHODS, (op[3], *vals), strict=True):
            out[m].append([kind, a, b, v])
    if lookup or old != out["contour"] or [x[:3] for x in old] != [x[:3] for x in ops]:
        raise ValueError("Changed commands")
    return out


def run(val, adr, amount, root, published):
    base.private(root)
    cases, texts, seal = base.answers(val.parent / "paired", val, False)
    draw = adr / "inputs/generated"
    script, h = base.SOURCES["draw8"]
    if (
        seal != base.DEVELOPMENT
        or digest(draw / "all/done.json") != h
        or digest(amount / "fit/all/done.json") != FIT
    ):
        raise ValueError("Changed source")
    _, idx = base.inputs(draw, "all", script)
    bank = load_fit(amount)
    stamp = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "draw": h,
        "validation": seal,
        "bank": FIT,
        "sources": [digest(Path(mod.__file__)) for mod in (base, reach)],
        "helpers": base.signature(
            (
                "paired_program_peers",
                "fit_contour_amounts",
                "project_contour_amounts",
                "project_stitch_addresses",
                "fit_stitch_address_table",
                "score_stitch_program",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            d = base.archive(draw, idx, i)
            if d["design"] != cases[i - 1]["design_id"]:
                raise ValueError("Wrong input")
            result = {
                k: predict(k, texts[k][i - 1], d["drawings"][k], bank) for k in ARMS
            }
            rows.append({"rank": i, "input": idx[f"case_{i:03d}.json"], **result})
            if i % 100 == 0:
                print(i, flush=True)
        if n == 500 and [sum(x[k] is None for x in rows) for k in ARMS] != [32, 26]:
            raise ValueError("Rejection drift")
        prev.p.writer.save(out, part, rows, published)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "amount", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))

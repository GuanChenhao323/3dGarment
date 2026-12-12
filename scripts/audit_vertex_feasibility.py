"""Certify single and adjacent seam conflicts on frozen reference addresses."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from draw_port_stream import archive, checked
from free_boundary_lengths import restore
from grade_port_stream import score_archive
from grade_reachable_vertex import ALL, PAIRS
from guard_cut_geometry import failures
from minimum_seam_radius import isolated
from predict_reachable_vertex import sources
from predict_stitch_program import digest, read, record_json
from probe_free_boundary import radius
from score_joint_runs import effect
from score_stitch_program import parse_output
from score_stitch_vertex import compare
from seam_fragments import signature
from shared_lengths import slopes
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

B = 10.0
EPS = 1e-5
METRICS = (
    "raw_over",
    "chord",
    "isolated",
    "isolated_fail",
    "joint_only",
    "self_proof",
    "pair_proof",
    "feasible",
    "cut_witness",
)
ZERO = (0.0, 0.0)


def rows_for(p, ops):
    # Each nonnegative residual half-space has form g + sum_j w_j dot u_j <= 0.
    for i, op in enumerate(ops):
        lo, hi = slopes(op)
        edges = []
        for name, j in op[1:3]:
            e = p.edge((name, j))
            d = e.pts[-1] - e.pts[0]
            span = abs(d).sum()
            length = e.length()
            if span < 1e-8:
                break
            edges.append(
                (name, p.panels[name].endpoints[j], length, length * np.sign(d) / span)
            )
        if len(edges) != 2:
            continue
        for x, y in ((lo, -1.0), (-hi, 1.0)):
            g = -3.0
            w = {}
            independent = 0.0
            for (name, (start, end), length, v), c in zip(edges, (x, y), strict=True):
                g += length * c
                independent += 2 * abs(c) * max(abs(v))
                for j, s in ((start, -1.0), (end, 1.0)):
                    key = (name, int(j))
                    w[key] = w.get(key, 0) + s * c * v
            yield (
                i,
                float(g),
                {k: tuple(map(float, v)) for k, v in w.items()},
                float(independent),
            )


def bound(left, right, t):
    _, a, x, _ = left
    _, b, y, _ = right
    total = t * a + (1 - t) * b
    for j in x.keys() | y.keys():
        u, v = x.get(j, ZERO)
        r, s = y.get(j, ZERO)
        total -= B * max(abs(t * u + (1 - t) * r), abs(t * v + (1 - t) * s))
    return total


def best_pair(left, right):
    # In 2-D infinity norm, slopes only change at x+y=0 or x-y=0.
    x, y = left[2], right[2]
    values = {0.0, 1.0}
    for j in x.keys() & y.keys():
        a, b = x[j]
        c, d = y[j]
        for u, v in ((a + b, c + d), (a - b, c - d)):
            if u * v < 0:
                values.add(v / (v - u))
    return max((bound(left, right, t), t) for t in values)


def certificates(rows):
    chord = set()
    single = set()
    adjacent = defaultdict(list)
    for j, r in enumerate(rows):
        i, g, w, c = r
        if g > B * c + EPS:
            chord.add(i)
        if bound(r, r, 1) > EPS:
            single.add(i)
        for k in w:
            adjacent[k].append(j)
    pairs = sorted(
        {
            (a, b)
            for ids in adjacent.values()
            for a, b in combinations(ids, 2)
            if rows[a][0] != rows[b][0]
        }
    )
    best = None
    for a, b in pairs:
        x, y = rows[a], rows[b]
        if max(x[1], y[1]) <= EPS:
            continue
        val, t = best_pair(x, y)
        if val > EPS and (best is None or val > best["mm"]):
            best = {"rows": [a, b], "t": t, "mm": val}
    return sorted(chord), sorted(single), best


def diagnose(p, ops):
    over = compare(p, ops)
    chord, single, pair = certificates(list(rows_for(p, ops)))
    _, blocked = isolated(p, ops)
    if not set(chord) <= set(blocked) <= over or not set(chord) <= set(single) <= over:
        raise ValueError("Invalid individual certificate")
    sol = radius(p, ops, True) if not blocked else None
    feasible = int(sol is not None and sol["radius"] <= B + EPS)
    cut = int(feasible and not failures(restore(p, sol)))
    self_proof = int(not blocked and bool(single))
    pair_proof = int(not blocked and not single and pair is not None)
    if feasible and (self_proof or pair_proof):
        raise ValueError("Certificate conflicts with feasible solution")
    z = {
        "raw_over": len(over),
        "chord": len(chord),
        "isolated": len(blocked),
        "isolated_fail": int(bool(blocked)),
        "joint_only": int(not blocked and not feasible),
        "self_proof": self_proof,
        "pair_proof": pair_proof,
        "feasible": feasible,
        "cut_witness": cut,
    }
    return z, {
        "chord": chord,
        "single": single,
        "blocked": blocked,
        "pair": pair,
        "solution": sol,
    }


def summarize(data):
    summary = []
    effects = []
    for support, g in groups(data):
        for tag in ("matched", "complete"):
            h = [r for r in g if r["addresses"] and (tag == "matched" or r["complete"])]
            if not h:
                continue
            for m in ALL:
                z = {k: sum(r[m][k] for r in h) for k in METRICS}
                if (
                    z["isolated_fail"] + z["joint_only"] + z["feasible"] != len(h)
                    or z["self_proof"] + z["pair_proof"] > z["joint_only"]
                ):
                    raise ValueError("Nonexclusive partition")
                summary.append(
                    {
                        "support": support,
                        "subset": tag,
                        "n": len(h),
                        "addresses": sum(r["addresses"] for r in h),
                        "method": m,
                        **z,
                    }
                )
            for a, b in PAIRS:
                delta = np.array([[r[a][k] - r[b][k] for k in METRICS] for r in h])
                for k, x, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                    effects.append({"subset": tag, **effect(support, a, b, k, x, ci)})
    return summary, effects


def run(pred, old, raw, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cfg, pf = archive(pred, "predict_reachable_vertex")
    baseline, bf = archive(old, "predict_stitch_vertex")
    anchor, af = score_archive(raw, "score_stitch_vertex")
    if (
        cfg["small"]
        or cfg["helpers"] != sources()
        or cfg["vertex"] != digest(old / "all/done.json")
        or baseline["paired"] != cfg["paired"]
        or anchor["input"] != digest(old / "protocol.json")
    ):
        raise ValueError("Wrong drawing cohort")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "draw_port_stream",
                    "grade_port_stream",
                    "grade_reachable_vertex",
                    "score_stitch_vertex",
                    "minimum_seam_radius",
                    "shared_lengths",
                    "free_boundary_lengths",
                    "probe_free_boundary",
                    "guard_cut_geometry",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
            "input": digest(pred / "all/done.json"),
            "anchor": digest(raw / "all/done.json"),
            "budget": B,
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    n = 8 if first else 500
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        item = checked(pred, pf, i)
        original = checked(old, bf, i)
        a = checked(raw, af, i)
        if item["vertex"] != bf[name] or a["prediction"] != bf[name]:
            raise ValueError("Different drawing")
        path = out / name
        if not path.exists():
            ops = a["trace"]["paired"]["ops"]
            row = {
                "rank": i,
                "source": stamp,
                "unseen": a["unseen"],
                "addresses": len(ops),
                "complete": a["paired"]["complete"],
                "proof": {},
            }
            for m in ALL:
                d = original["paired"] if m == "paired" else item[m]["drawing"]
                if (
                    d["status"] != "ok"
                    or d["geometry"]["stitches"]
                    != original["paired"]["geometry"]["stitches"]
                ):
                    raise ValueError("Changed pairing or rejection")
                if ops:
                    p = parse_output(compact(d["geometry"]), "geometry")[0]
                    row[m], row["proof"][m] = diagnose(p, ops)
            if ops and row["paired"]["raw_over"] != a["paired"]["over"]:
                raise ValueError("Raw violation mismatch")
            record_json(path, json.loads(compact(row)))
        r = read(path)
        if r["rank"] != i or r["source"] != stamp:
            raise ValueError("Wrong record")
        del r["proof"]
        rows.append(r)
        files[name] = digest(path)
        if i % 25 == 0:
            print(i, flush=True)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    for name, table in zip(
        ("summary.csv", "contrasts.csv"), summarize(rows), strict=True
    ):
        write(folder / name, table)
        files[folder.name + "/" + name] = digest(folder / name)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "old", "raw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

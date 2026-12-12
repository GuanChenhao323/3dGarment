"""Measure how much topology error can be explained by boundary subdivision alone."""

import argparse
import json
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import PanelGraphs, contour_key, structure
from summarize_visual_mates import write

ARMS = ("plain", "pooled", "query")
FIELDS = (
    "valid",
    "panel_count",
    "one_edge",
    "multiset",
    "connectivity",
    "both",
    "coarse",
    "free",
    "exact",
    "shorter",
    "longer",
    "mixed",
    "shifted",
    "shifted_one",
)


def coalesce(sizes, seams):
    """Contract runs of free edges or consecutive co-sewn edges across distinct panels."""
    mate = {}
    for a, b, f in seams:
        mate[a] = (b, f)
        mate[b] = (a, f)
    groups = {}
    counts = {}
    for p, n in sizes.items():
        starts = []
        for j in range(n):
            prev = mate.get((p, (j - 1) % n))
            cur = mate.get((p, j))
            if prev is None and cur is None:
                continue
            if prev and cur:
                (q, i), f = prev
                if q != p and cur == ((q, (i + 1 - 2 * f) % sizes[q]), f):
                    continue
            starts.append(j)
        if not starts:
            starts = [0]
        counts[p] = len(starts)
        k = -1
        for j in range(n):
            if j in starts:
                k += 1
            groups[p, j] = (p, k % len(starts))
    pairs = {(*sorted((groups[a], groups[b])), f) for a, b, f in seams}
    return counts, sorted(pairs)


def compare(g, t, graphs):
    s, a = g
    z, b = t
    v = dict.fromkeys(FIELDS, 0)
    v["valid"] = 1
    if len(s) != len(z):
        return v
    x, y = sorted(s.values()), sorted(z.values())
    diff = [p - q for p, q in zip(x, y, strict=True)]
    shared = sum((Counter(x) & Counter(y)).values())
    v.update(
        panel_count=1,
        one_edge=int(sum(map(abs, diff)) == 1),
        multiset=int(x == y),
        shorter=int(max(diff) <= 0 and x != y),
        longer=int(min(diff) >= 0 and x != y),
        mixed=int(min(diff) < 0 < max(diff)),
        shifted=len(s) - shared,
        shifted_one=int(shared == len(s) - 1),
    )
    if graphs.key(s, a) != graphs.key(z, b):
        return v
    coarse = contour_key(*coalesce(s, a)) == contour_key(*coalesce(z, b))
    free = contour_key(s, a, True) == contour_key(z, b, True)
    exact = contour_key(s, a) == contour_key(z, b)
    if not exact <= free <= coarse:
        raise ValueError("Non-nested comparison")
    v.update(
        connectivity=1,
        both=v["multiset"],
        coarse=int(coarse),
        free=int(free),
        exact=int(exact),
    )
    return v


def run(paired, refs, serial, grade, pred, query, score, out, first):
    from score_serial_plain import sources

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases, _, pairs, unseen = sources(paired, refs, serial, grade, pred)
    ctrl = read(score / "protocol.json")
    lock = read(score / "topology/done.json")
    if (
        len(cases) != 500
        or ctrl["refs"] != digest(refs)
        or lock["source"] != digest(score / "protocol.json")
        or ctrl["code"] != digest(Path(__file__).with_name("score_visual_query.py"))
        or ctrl["query"] != [digest(query / m / "sealed.json") for m in ARMS[1:]]
    ):
        raise ValueError("Wrong scores")
    draws = {"plain": [d for d, _ in pairs]}
    for m in ARMS[1:]:
        if read(query / m / "sealed.json")["files"]["draw.json"] != digest(
            query / m / "draw.json"
        ):
            raise ValueError("Unsealed predictions")
        draws[m] = read(query / m / "draw.json")
    graphs = PanelGraphs()
    rows = []
    for i, case in enumerate(cases[:8] if first else cases, 1):
        path = score / "topology" / f"case_{i:03d}.json"
        if digest(path) != lock["files"][path.name]:
            raise ValueError("Wrong topology")
        prev = read(path)
        truth = structure(json.loads(case["geometry_text"]))
        row = {"rank": i, "unseen": unseen[i - 1]}
        for m in ARMS:
            d = draws[m][i - 1]
            v = (
                compare(structure(d["geometry"]), truth, graphs)
                if d["status"] == "ok"
                else dict.fromkeys(FIELDS, 0)
            )
            if (
                not d["rank"] == prev["rank"] == i
                or row["unseen"] != prev["unseen"]
                or any(
                    prev[m][k] != v[k]
                    for k in ("valid", "exact", "panel_count", "multiset")
                )
            ):
                raise ValueError("Changed control")
            row[m] = v
        rows.append(row)
    table = []
    for tag, g in groups(rows):
        for m in ARMS:
            totals = {k: sum(x[m][k] for x in g) for k in FIELDS}
            if totals["panel_count"] != sum(
                totals[k] for k in ("multiset", "shorter", "longer", "mixed")
            ):
                raise ValueError("Incomplete partition")
            table.append(dict(support=tag, n=len(g), method=m, **totals))
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                ("stitch_topology", "score_serial_plain", "solve_shared_lengths")
            ),
            "source": digest(score / "topology/done.json"),
            "rows": rows,
        },
    )
    write(out / "summary.csv", table)
    print("complete", len(rows), len(table), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "serial", "grade", "pred", "query", "score", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

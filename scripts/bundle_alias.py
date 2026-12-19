"""Discover paired vector states with a common numerical request on training designs."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from audit_ordered_amounts import inventory
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from fit_bundle_axis import load_fit
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

SPEC = Path("docs/bundle-alias.md")


def compatible(a, b):
    return a[1] == b[1] and (not a[1] or abs(a[2] - b[2]) <= 1e-6)


def mapping(pairs):
    if len(pairs) < 32:
        return None
    counts = Counter()
    linked = {}
    values = set()
    for a, b in pairs:
        if linked.setdefault(a[0], b[0]) != b[0] or not compatible(a, b):
            return None
        counts[a[0]] += 1
        if a[1]:
            values.add(round(a[2], 6))
    if (
        len(set(linked.values())) != len(linked)
        or sum(v >= 8 for v in counts.values()) < 2
        or len(values) < 8
    ):
        return None
    return sorted((a, b, counts[a]) for a, b in linked.items())


def rows_from(t, options, n):
    rows = [{} for _ in range(n)]
    kinds = {}
    for h, i, j, c, a, b in t:
        if i >= n:
            continue
        h, i, j = int(h), int(i), int(j)
        if (h, j) not in kinds:
            varying = {op[0] for _, op, lo, hi in options[h, j] if lo < hi}
            if len(varying) > 1:
                raise ValueError("Mixed varying kinds")
            kinds[h, j] = next(iter(varying), "")
        k = kinds[h, j]
        if bool(k) != (a < b) or h in rows[i] or not a <= c <= b:
            raise ValueError("Malformed training interval")
        rows[i][h] = (j, k, float(c))
    if not all(rows):
        raise ValueError("Missing training design")
    return rows


def discover(rows):
    index = defaultdict(set)
    for i, row in enumerate(rows):
        for h in row:
            index[h].add(i)
    eligible = {h for h, items in index.items() if len(items) >= 32}
    counts = Counter(
        pair for row in rows for pair in combinations(sorted(row.keys() & eligible), 2)
    )
    links = []
    tested = 0
    for (h, k), n in sorted(counts.items()):
        if n < 32:
            continue
        tested += 1
        ids = sorted(index[h] & index[k])
        if len(ids) != n:
            raise ValueError("Support mismatch")
        matched = mapping([(rows[i][h], rows[i][k]) for i in ids])
        if matched:
            links.append([h, k, n, [list(v) for v in matched]])
    return tested, links


def rotate(ids):
    j = len(ids) // 2
    return ids[j:] + ids[:j]


def evaluate(rows, n, links):
    seen = {tuple(sorted(r)) for r in rows[:n]}
    novel = {i for i in range(n, len(rows)) if tuple(sorted(rows[i])) not in seen}
    events = []
    for h, k, _, states in links:
        lut = {x: y for x, y, _ in states}
        idx = [i for i in range(n, len(rows)) if h in rows[i] and k in rows[i]]
        groups = defaultdict(list)
        for i in idx:
            groups[rows[i][h][0], rows[i][k][0]].append(i)
        perm = {
            a: b for v in groups.values() for a, b in zip(v, rotate(v), strict=True)
        }
        for i, j in zip(idx, rotate(idx), strict=True):
            a = rows[i][h]
            trials = []
            for t in (i, j, perm[i]):
                b = rows[t][k]
                label = int(lut.get(a[0]) == b[0])
                trials.append((label, int(label and compatible(a, b))))
            events.append((i, h, k, int(bool(a[1] or rows[i][k][1])), trials))
    table = []
    for tag, cohort in (("held", set(range(n, len(rows)))), ("unseen", novel)):
        for subset in ("all", "changing"):
            subset_rows = [
                r for r in events if r[0] in cohort and (subset == "all" or r[3])
            ]
            covered = {r[0] for r in subset_rows}
            for pos, method in enumerate(("real", "rotate", "within")):
                failed = {r[0] for r in subset_rows if not r[4][pos][1]}
                table.append(
                    {
                        "support": tag,
                        "subset": subset,
                        "method": method,
                        "n": len(cohort),
                        "covered": len(covered),
                        "clean": len(covered - failed),
                        "endpoints": len(
                            {(r[0], z) for r in subset_rows for z in r[1:3]}
                        ),
                        "pairs": len({r[1:3] for r in subset_rows}),
                        "cases": len(subset_rows),
                        "labels": sum(r[4][pos][0] for r in subset_rows),
                        "hits": sum(r[4][pos][1] for r in subset_rows),
                    }
                )
    return table


def source(root):
    folder = root / "interval_metric"
    train = read(folder / "protocol.json")
    p = folder / "records.npy"
    model = root / "typed_fit/all/done.json"
    if (
        digest(p) != train["records"]
        or train["bank"] != digest(model)
        or train["axis"] != digest(root / "axis_fit/full.json")
        or read(folder / "all/done.json")["source"] != digest(folder / "protocol.json")
    ):
        raise ValueError("Training source mismatch")
    return folder, p, model, train


def run(root, data, first, published):
    private(root)
    folder, p, model, train = source(root)
    options = inventory(read(model), load_fit(root, data, train))
    out = root / "bundle_alias"
    out.mkdir(exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "audit_ordered_amounts",
                "fit_bundle_axis",
                "predict_bundle_axis",
                "direct_gather_mode",
            )
        ),
        "origin": digest(folder / "protocol.json"),
        "spec": digest(SPEC),
    }
    record_json(out / "protocol.json", meta)
    if not first:
        inputs(out, "first", Path(__file__).stem)
    t = np.load(p, allow_pickle=False)
    total, n = (128, 96) if first else (10000, 8000)
    rows = rows_from(t, options, total)
    tested, links = discover(rows[:n])
    scores = evaluate(rows, n, links)
    part = "first" if first else "all"
    path = out / (part + "_links.json")
    record_json(
        path,
        {"source": digest(out / "protocol.json"), "tested": tested, "links": links},
    )
    name = "opalias_scores.csv"
    if not published:
        finish(out, part, {path.name: digest(path)}, {name: scores})
    _, old = inputs(out, part, Path(__file__).stem)
    tab = out / part / name
    if (
        old[path.name] != digest(path)
        or tab.read_bytes() != render(scores)
        or published
        and tab.read_bytes() != Path("reports", name).read_bytes()
    ):
        raise ValueError("Changed support")
    print("tested", tested, "links", len(links))
    print(name, digest(tab))
    print(digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

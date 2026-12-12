"""Diagnostic only. Find minimum free-run edits to the reference up to cyclic isomorphism."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read, record_json
from scipy.optimize import linear_sum_assignment
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import write


def segments(sizes, seams):
    mate = {}
    for a, b, f in seams:
        mate[a] = (b, f)
        mate[b] = (a, f)
    nxt = {}
    runs = {}
    for p, n in sizes.items():
        ring = [
            (p, j) for j in range(n) if (p, j) in mate or (p, (j - 1) % n) in mate
        ] or [(p, 0)]
        for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
            nxt[a] = b
            if a not in mate:
                width = (b[1] - a[1]) % n or n
                spans = 1 + int(a[1] + width > n)
                runs[a] = (width, spans)
    return nxt, mate, runs


def walk(src, root):
    nxt, mate, _ = src
    queue = [root]
    ids = {root: 0}
    table = []
    for a in queue:
        b = nxt[a]
        if b not in ids:
            ids[b] = len(queue)
            queue.append(b)
        if a in mate:
            c, f = mate[a]
            if c not in ids:
                ids[c] = len(queue)
                queue.append(c)
            table.append((ids[b], ids[c], f))
        else:
            table.append((ids[b], -1, -1))
    return tuple(table), queue


def components(src):
    pending = set(src[0])
    result = []
    while pending:
        tab, vertices = walk(src, min(pending))
        pending.difference_update(vertices)
        result.append((tab, vertices))
    return result


def assign(src, dst, cap):
    left = components(src)
    right = components(dst)
    if len(left) != len(right):
        return None
    links = {}
    costs = []
    for i, (tab, vertices) in enumerate(left):
        row = []
        for j, (_, candidates) in enumerate(right):
            best = 1000000
            for root in candidates:
                key, targets = walk(dst, root)
                if key != tab:
                    continue
                lengths = {
                    a: dst[2][b][0]
                    for a, b in zip(vertices, targets, strict=True)
                    if a in src[2]
                }
                if any(
                    not src[2][a][1] <= n <= src[2][a][1] * cap
                    for a, n in lengths.items()
                ):
                    continue
                count = sum(n != src[2][a][0] for a, n in lengths.items())
                if count < best:
                    best = count
                    links[i, j] = lengths
            row.append(best)
        costs.append(row)
    result = {}
    for pair in zip(*linear_sum_assignment(costs), strict=True):
        if pair not in links:
            return None
        result.update(links[pair])
    return result


def rebuild(data, lengths):
    sizes, seams = data
    nxt, _, runs = segments(sizes, seams)
    if set(lengths) != set(runs):
        raise ValueError("Incomplete allocation")
    replacement = {}
    shifts = {}
    for p in sizes:
        j = 0
        for a in sorted(k for k in nxt if k[0] == p):
            shifts[a] = (p, j)
            j += lengths.get(a, 1)
        replacement[p] = j
    return replacement, [(shifts[a], shifts[b], f) for a, b, f in seams]


def audit(data, truth, cap):
    if contour_key(*data, True) != contour_key(*truth, True):
        return None
    x, y = segments(*data), segments(*truth)
    result = assign(x, y, cap)
    if result is None:
        return None
    if contour_key(*rebuild(data, result)) != contour_key(*truth):
        raise ValueError("Invalid witness")
    return {a: n for a, n in result.items() if x[2][a][0] != n}


def run(paired, refs, serial, grade, pred, draw, scores, out, first):
    from score_serial_plain import sources

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases, _, pairs, unseen = sources(paired, refs, serial, grade, pred)
    meta = read(scores / "protocol.json")
    proof = read(scores / "full/done.json")
    if (
        len(cases) != 500
        or meta["code"] != digest(Path(__file__).with_name("score_free_runs.py"))
        or proof["source"] != digest(scores / "protocol.json")
        or meta["pred"]
        != [digest(draw / m / "sealed.json") for m in ("blind", "image")]
        or read(draw / "protocol.json")["base"] != digest(pred / "sealed.json")
        or read(draw / "image.json")["classes"] != 5
    ):
        raise ValueError("Changed inputs")
    rows = []
    for i, (d, _) in enumerate(pairs[:8] if first else pairs, 1):
        path = scores / "full" / f"case_{i:03d}.json"
        old = read(path)
        if (
            digest(path) != proof["files"][path.name]
            or not i == old["rank"] == d["rank"]
            or old["unseen"] != unseen[i - 1]
        ):
            raise ValueError("Unpaired scores")
        row = {
            "rank": i,
            "unseen": unseen[i - 1],
            "witness": [],
            "eligible": 0,
            "reachable": 0,
            "single": 0,
            "multiple": 0,
            "image": 0,
            "blind": 0,
        }
        t = structure(json.loads(cases[i - 1]["geometry_text"]))
        if d["status"] == "ok" and not old["plain"]["exact"]:
            data = structure(d["geometry"])
            if contour_key(*data, True) == contour_key(*t, True):
                row["eligible"] = 1
                changes = audit(data, t, 5)
                if changes is not None:
                    if not changes:
                        raise ValueError("Empty witness")
                    row.update(
                        reachable=1,
                        single=int(len(changes) == 1),
                        multiple=int(len(changes) > 1),
                        witness=[[list(a), v] for a, v in changes.items()],
                    )
        if not old["plain"]["exact"]:
            for m in ("image", "blind"):
                row[m] = old[m]["exact"]
                if row[m] > row["reachable"]:
                    raise ValueError("Missing feasible case")
        rows.append(row)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                ("score_serial_plain", "stitch_topology", "solve_shared_lengths")
            ),
            "source": digest(scores / "full/done.json"),
            "rows": rows,
        },
    )
    table = [
        dict(
            support=tag,
            n=len(g),
            **{
                k: sum(r[k] for r in g)
                for k in (
                    "eligible",
                    "reachable",
                    "single",
                    "multiple",
                    "image",
                    "blind",
                )
            },
        )
        for tag, g in groups(rows)
    ]
    write(out / "summary.csv", table)
    print("complete", len(rows), len(table), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "serial", "grade", "pred", "draw", "scores", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

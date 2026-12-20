"""Find the smallest per-piece external stitch cap on frozen novel panel programs."""

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_stitch_address_table import config
from fragment_cover import Layout, bits, graph, verify
from generate_connected_donors import library
from measure_fragment_cover import SEALED
from plan_conditional_links import private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

OLD = "293c102292322f328a52028f3cf3dd3ebcbec2ce089e49b8908159591c0080fa"
POOLS = ("all", "nearest64")


def roots(t, i):
    row = t.panels[i]
    flags = []
    for j, u in enumerate(row):
        _, w, f, r = t.table[u]
        offset = (row.index(w) - j) % len(row) if w >= 0 and t.owner[w] == i else -1
        flags.append((f, r, offset))
    rotations = [tuple(flags[k:] + flags[:k]) for k in range(len(row))]
    key = min(rotations)
    return key, [v for v, q in zip(row, rotations, strict=True) if q == key]


def build(bank):
    lut = defaultdict(list)
    for j, t in enumerate(bank):
        for i in range(len(t.panels)):
            key, anchors = roots(t, i)
            lut[key].extend((j, u) for u in anchors)
    return lut


def embed(t, mask, u, s, v):
    todo = [(u, v)]
    mapped = {}
    used = set()
    outer = []
    while todo:
        x, y = todo.pop()
        if x in mapped:
            if mapped[x] != y:
                return None
            continue
        if y in used:
            return None
        a, b, f, r = t.table[x]
        c, d, g, k = s.table[y]
        if (f, r) != (g, k) or (b < 0) != (d < 0):
            return None
        used.add(y)
        mapped[x] = y
        todo.append((a, c))
        if b >= 0:
            if (mask >> t.owner[b]) & 1:
                todo.append((b, d))
            else:
                outer.append(d)
    if not used.isdisjoint(outer):
        return None
    return tuple(mapped.values()), tuple(mapped)


def find_source(t, bank, lut, allowed):
    choices = {}
    for i in range(len(t.panels)):
        key, anchors = roots(t, i)
        choices[i] = (
            anchors[0],
            [(j, v) for j, v in lut.get(key, []) if allowed is None or j in allowed],
        )

    @lru_cache(None)
    def find(mask):
        i = min(bits(mask), key=lambda i: len(choices[i][1]))
        u, starts = choices[i]
        for j, v in starts:
            hit = embed(t, mask, u, bank[j], v)
            if hit:
                return (j, *hit)
        return None

    return find


def width(t, mask):
    return sum(
        c for i in bits(mask) for j, c in t.counts[i].items() if not (mask >> j) & 1
    )


def cover(t, find, limit):
    n = len(t.panels)
    degree = [sum(v.values()) for v in t.counts]

    @lru_cache(None)
    def search(left):
        if not left:
            return ()
        pivot = max(bits(left), key=degree.__getitem__)
        if degree[pivot] <= limit:
            singles = tuple(1 << i for i in bits(left))
            return singles if all(map(find, singles)) else None
        seen = set()

        def grow(m, front):
            if m in seen:
                return None
            seen.add(m)
            if find(m) is None:
                return None
            if width(t, m) <= limit:
                tail = search(left ^ m)
                if tail is not None:
                    return (m, *tail)
            options = front & left & ~m
            # If no two-panel embedding exists, that contact must be cut.
            forced = 0
            for i in bits(m):
                for j, c in t.counts[i].items():
                    if (m >> j) & 1:
                        continue
                    if not (options >> j) & 1 or find((1 << i) | (1 << j)) is None:
                        forced += c
                        options &= ~(1 << j)
            if forced > limit:
                return None
            for j in sorted(bits(options), key=lambda j: width(t, m | (1 << j))):
                result = grow(m | (1 << j), front | t.adj[j])
                if result is not None:
                    return result
            return None

        return grow(1 << pivot, t.adj[pivot])

    return search((1 << n) - 1)


def minimum(t, bank, lut, allowed, cap):
    find = find_source(t, bank, lut, allowed)
    if cover(t, find, 4) is not None:
        raise ValueError("Unexpected bounded hit")
    lo, hi = 4, cap
    while hi > lo + 1:
        mid = (lo + hi) // 2
        if cover(t, find, mid) is None:
            lo = mid
        else:
            hi = mid
    parts = cover(t, find, hi)
    if not parts or cover(t, find, hi - 1) is not None:
        raise ValueError("Missing bracket")
    recipe = [find(m) for m in parts]
    widths = [width(t, m) for m in parts]
    if max(widths) != hi:
        raise ValueError("Loose bound")
    verify(t, {j: bank[j].table for j, _, _ in recipe}, recipe, True, hi)
    return {
        "width": hi,
        "pieces": widths,
        "recipe": recipe,
        "subsets": find.cache_info().misses,
    }


def tables(rows):
    counts = []
    for k in POOLS:
        vals = [r["results"][k] for r in rows if r["novel"]]
        levels = [v["width"] for v in vals if v]
        if (
            len(vals) != 42
            or len(levels) != {"all": 36, "nearest64": 10}[k]
            or levels.count(4) != {"all": 8, "nearest64": 1}[k]
        ):
            raise ValueError("Population changed")
        for cap in range(4, 21):
            counts.append(
                {
                    "pool": k,
                    "cap": cap,
                    "n": 42,
                    "new": levels.count(cap),
                    "cumulative": sum(z <= cap for z in levels),
                    "unreachable": 42 - len(levels),
                }
            )
    return {"minports_curve.csv": counts}


def run(root, paired, refs, published):
    from marginal_draw import seal
    from plan_conditional_links import PILOT

    private(root)
    out = root / "minimum_panel_ports"
    src = root / "connected_donors"
    prior = root / "panel_port_limit"
    near, idx = inputs(src, "all", "generate_connected_donors")
    old, prev = inputs(prior, "all", "check_panel_port_limit")
    if (
        digest(src / "all/done.json") != SEALED
        or digest(prior / "all/done.json") != OLD
        or near["training"] != config(paired)
        or old["sources"][-1] != digest(refs)
    ):
        raise ValueError("Cohort drift")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "measure_fragment_cover",
                "fragment_cover",
                "connected_seam_cuts",
                "audit_ordered_instructions",
                "generate_connected_donors",
                "fit_stitch_address_table",
                "marginal_draw",
                "score_stitch_program",
                "score_rule_recovery",
                "score_coupled_images",
                "stitch_topology",
                "compare_vertex_transfer",
                "draw_port_stream",
            )
        ),
        "sources": [SEALED, OLD],
        "plan": digest(Path("docs/minimum-panel-ports.md")),
    }
    truth = cohort(paired, refs)
    bank = [Layout(graph((s, t), ops=ops)) for s, t, ops in library(paired)]
    lut = build(bank)
    rows = []
    jobs = {k: [] for k in POOLS}
    for i in range(1, 501):
        ref = checked(prior, prev, i)
        name = f"case_{i:03d}.json"
        row = {
            "rank": i,
            "input": [prev[name], idx[name]],
            "novel": ref["novel"],
            "results": {},
        }
        rows.append(row)
        if not ref["novel"]:
            continue
        for k in POOLS:
            reason = ref["scores"][k]["roles"]["reason"]
            if reason in ("width", "conflict"):
                jobs[k].append((i, ref["cap"]))
            else:
                row["results"][k] = {"width": 4} if reason == "passed" else None

    def search(k, i, cap):
        ref = truth[i - 1]
        t = Layout(
            graph(
                structure(json.loads(ref["geometry_text"])),
                truth=expected(*reference(ref)),
            )
        )
        allowed = None if k == "all" else set(checked(src, idx, i)["neighbors"])
        return json.loads(json.dumps(minimum(t, bank, lut, allowed, cap)))

    pilot = {(k, i): search(k, i, c) for k in POOLS for i, c in jobs[k][:2]}
    print("pilot", len(pilot), flush=True)
    for k in POOLS:
        for i, c in jobs[k]:
            v = search(k, i, c)
            if pilot.get((k, i), v) != v:
                raise ValueError("Pilot drift")
            rows[i - 1]["results"][k] = v
        print(k, len(jobs[k]), flush=True)
    extra = tables(rows)
    if not published:
        seal(out, stamp, [r for r in rows if r["rank"] in PILOT], True, {})
        seal(out, stamp, rows, False, extra)
    meta, files = inputs(out, "all", Path(__file__).stem)
    if meta != stamp:
        raise ValueError("Changed study")
    for row in rows:
        if checked(out, files, row["rank"]) != {
            **row,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Witness drift")
    for name, table in extra.items():
        path = out / "all" / name
        if (
            path.read_bytes() != render(table)
            or published
            and path.read_bytes() != (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Changed table")
        print(name, digest(path))
    print(digest(out / "all/done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

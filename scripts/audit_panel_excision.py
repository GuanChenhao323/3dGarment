"""Count first discrepancies and exact retained boundaries after local panel replacement."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import networkx as nx
from audit_paired_runs import semantics
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_cycle_options import OLD
from grade_panel_inventory import SUBSETS
from ordered_drawings import sew_key
from paired8_transfer import load_sources
from paired_program_peers import archive
from paired_runs import descriptors
from predict_stitch_program import digest
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.eval.metrics import match_panels

PLAN = Path("docs/panel-excision.md")
ARMS = ("geometry", "program")
STAGES = (
    "rejected",
    "panels_less",
    "panels_more",
    "stitches_less",
    "stitches_more",
    "degree",
    "incidence",
    "panel_map",
    "within_panels",
    "complete",
)


def obstacle(a, b, mapping):
    for name, x, y in zip(("panels", "stitches"), a, b, strict=True):
        if len(x) != len(y):
            return name + ("_less" if len(x) < len(y) else "_more")

    def graph(z):
        g = nx.MultiGraph()
        g.add_nodes_from(z[0])
        g.add_edges_from((p, q) for (p, _), (q, _), _ in z[1])
        return g

    x, y = graph(a), graph(b)
    if sorted(dict(x.degree).values()) != sorted(dict(y.degree).values()):
        return "degree"

    def contacts(g, m):
        return Counter(tuple(sorted((m[u], m[v]))) for u, v in g.edges())

    if contacts(x, mapping()) == contacts(y, {k: k for k in y}):
        return "within_panels"
    return "panel_map" if nx.is_isomorphic(x, y) else "incidence"


def cuts(g, keep):
    sizes, links = g
    options = defaultdict(list)
    for drop in combinations(sorted(sizes), len(sizes) - keep):
        left = {p: n for p, n in sizes.items() if p not in drop}
        core = []
        stubs = []
        for a, b, f in links:
            if a[0] in left and b[0] in left:
                core.append((a, b, f))
            elif (a[0] in left) != (b[0] in left):
                stubs.append((a if a[0] in left else b, f))
        if core:
            key = (tuple(sorted(left.values())), len(core), sum(f for _, _, f in core))
            options[key].append((drop, left, core, stubs))
    return options


def boundary(item, marked):
    _drop, left, core, stubs = item
    if not marked or not stubs:
        return contour_key(left, core)
    # Same multiset of retained panel sizes on both sides. Use an absent
    # ring size so a dummy cap can never be matched to a real panel.
    n = 1
    while n in left.values():
        n += 1
    sizes = dict(left)
    links = list(core)
    for j, (a, f) in enumerate(stubs):
        cap = ("cap", j)
        sizes[cap] = n
        links.append((a, (cap, 0), f))
    return contour_key(sizes, links)


def search(a, b):
    na, nb = len(a[0]), len(b[0])
    out = {}
    for keep in range(
        min(na, nb), max((max(na, nb) + 1) // 2, max(na, nb) - 2) - 1, -1
    ):
        d = max(na, nb) - keep
        if d == 0:
            continue
        x, y = cuts(a, keep), cuts(b, keep)
        for k in sorted(x.keys() & y.keys()):
            for policy in ("fixed", "relaxed"):
                if policy in out:
                    continue
                index = {boundary(item, policy == "fixed"): item[0] for item in y[k]}
                for item in x[k]:
                    code = boundary(item, policy == "fixed")
                    if code in index:
                        out[policy] = {
                            "cost": d,
                            "draw": list(item[0]),
                            "target": list(index[code]),
                            "kept": keep,
                        }
                        break
            if len(out) == 2:
                break
        if len(out) == 2:
            break
    if "fixed" in out and out["fixed"]["cost"] < out["relaxed"]["cost"]:
        raise ValueError("Inconsistent cut")
    return out


def evaluate(i, ref, draw, grade, texts, prior):
    target = structure(json.loads(ref["geometry_text"]))
    keys = descriptors(target)
    result = {}
    for arm in ARMS:
        past = prior["scores"][arm]["shape_contour"]
        raw = grade["results"][arm + "_equal"]
        valid = "invalid" not in draw["drawings"][arm]
        if valid != bool(past["valid"]) or int(valid) + raw["generation_rejected"] != 1:
            raise ValueError("Rejection drift")
        if not valid:
            result[arm] = {"stage": "rejected"}
            continue
        line = texts[arm][i - 1]
        g = structure(json.loads(line))

        def mapping(line=line, arm=arm):
            m = match_panels(parse_output(line, arm)[0], reference(ref)[0])
            return {p: q for p, q, _ in m["pairs"]}

        stage = "complete" if raw["complete"] else obstacle(g, target, mapping)
        hits = {k: int(v == keys[k]) for k, v in descriptors(g).items()}
        if (
            hits["exact"] != past["exact_order"]
            or int(sew_key(g) == sew_key(target)) != past["sewn_order"]
            or not hits["exact"] <= hits["free"] <= hits["joint"]
        ):
            raise ValueError("Structural drift")
        edits = {} if hits["exact"] else search(g, target)
        result[arm] = {"stage": stage, **hits, **edits}
    return {
        "unseen": prior["unseen"],
        "novel": prior["novel"],
        "mixed": semantics(target, ref)["has_mixed"],
        "result": result,
    }


def opportunity(items, mixed):
    hits = {
        k: int(any(v.get(k) for v in items))
        for k in ("exact", "free", "paired", "joint")
    }
    gain = hits["joint"] - hits["free"]
    costs = {
        k: min((v[k]["cost"] for v in items if k in v), default=3)
        if not hits["exact"]
        else 0
        for k in ("fixed", "relaxed")
    }
    z = {k + str(j): int(costs[k] == j) for k in costs for j in (1, 2)}
    return {
        **hits,
        "new_runs": gain,
        "mixed_target": int(mixed and gain),
        **z,
        "relax_only": int(costs["fixed"] == 3 and costs["relaxed"] < 3),
    }


def tables(rows):
    stages = []
    local = []
    for sub, n in SUBSETS:
        group = [r for r in rows if sub == "all" or r[sub]]
        if len(group) != n:
            raise ValueError("Cohort drift")
        for arm in (*ARMS, "union"):
            meta = {"subset": sub, "source": arm, "n": n}
            if arm != "union":
                c = Counter(r["result"][arm]["stage"] for r in group)
                if c.keys() - set(STAGES):
                    raise ValueError("Unknown stage")
                stages.append({**meta, **{k: c[k] for k in STAGES}})
            stats = Counter()
            for r in group:
                stats.update(
                    opportunity(
                        list(r["result"].values())
                        if arm == "union"
                        else [r["result"][arm]],
                        r["mixed"],
                    )
                )
            local.append({**meta, **dict(stats)})
    return {"excision_obstacles.csv": stages, "excision_opportunities.csv": local}


def run(val, adr, refs, root, first, published):
    hashes, source, _, cases, texts, truth = load_sources(val, adr, refs)
    old = root / "cross_scores"
    meta, idx = inputs(old, "all", "grade_cycle_amounts")
    if digest(old / "all/done.json") != OLD or digest(refs) != meta["refs"]:
        raise ValueError("Archive mismatch")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "drawings": hashes,
        "prev": OLD,
        "refs": digest(refs),
        "metrics": digest(Path("sewable/eval/metrics.py")),
        "helpers": signature(
            (
                "grade_cycle_options",
                "grade_panel_inventory",
                "paired8_transfer",
                "score_stitch_program",
                "paired_program_peers",
                "draw_port_stream",
                "audit_paired_runs",
                "paired_runs",
                "ordered_drawings",
                "stitch_topology",
            )
        ),
    }
    path = root / "panel_excision"

    def one(i, name):
        prior = checked(old, idx, i)
        draw, grade, keys = source(i)
        r = truth[i - 1]
        if any(cases[i - 1][k] != r[k] for k in ("design_id", "garment_id", "images")):
            raise ValueError("Rank mismatch")
        return {
            "input": [keys["draw8"], keys["grade8"], idx[name]],
            **evaluate(i, r, draw, grade, texts, prior),
        }

    if published:
        record, output_idx = inputs(path, "all", Path(__file__).stem)
        # The first published reader shadowed the input index. Allow only
        # that producer or this one, and always recompute every verdict.
        original = "154e8e4e95a3435edf146d780747144901deaf64a3b88fd89f6a21f0b4905f8c"
        if record.get("code") == original:
            stamp["code"] = original
        if record != stamp:
            raise ValueError("Protocol drift")
        rows = []
        for i in range(1, 501):
            row = one(i, f"case_{i:03d}.json")
            saved = checked(path, output_idx, i)
            if any(saved[k] != v for k, v in row.items()):
                raise ValueError("Verdict drift")
            rows.append(row)
        for k, v in tables(rows).items():
            if (
                render(v) != (path / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced paired panel excisions")
        return
    archive(path, stamp, first, one, tables)
    folder = path / ("first" if first else "all")
    for f in sorted(folder.glob("*.csv")):
        print(f.name, digest(f))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

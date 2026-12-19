"""Bound recovery on a fixed predicted graph even under unrestricted sewing-line reassignment."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import networkx as nx
import torch
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_four_free import SOURCES as ORIGINAL
from draw_four_free import block, fetch, sources, validate
from draw_port_stream import checked
from grade_four_free import SOURCES, SUPPORT
from grade_stitch_vertex import sealed
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from scipy.optimize import linear_sum_assignment
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

METHODS = ("separate", "procedure", "length", "equal")
LEVELS = ("kind", "side", "three")
REASONS = (
    "count",
    "graph",
    "kind",
    "side",
    "three",
    "possible",
    "unresolved",
    "missing",
)


def incidence(links):
    g = nx.MultiGraph()
    used = set()
    for a, b in sorted(links):
        if a == b or a in used or b in used:
            raise ValueError("Repeated port")
        used.update((a, b))
        g.add_edge(a[0], b[0])
    return g


def groups(links, mapping):
    out = defaultdict(list)
    for a, b in sorted(links):
        u, v = mapping[a[0]], mapping[b[0]]
        out[tuple(sorted((u, v)))].append((a, b))
    return out


def cost(op, truth, mapping, level):
    kind, donor, v, length = truth
    a, b = tuple(op[1]), tuple(op[2])
    # A self-stitch can always be ordered to put its donor on the desired side.
    direction = a if mapping[a[0]] == donor[0] else b
    return int(not agreement(kind, v, length, op, direction).get(level, 0))


def minimum(ops, reference, blocks, targets, mapping, level):
    total = 0
    for key, src in blocks.items():
        dst = targets[key]
        if len(src) != len(dst):
            raise ValueError("Different multiplicity")
        if len(src) == 1:
            total += cost(ops[src[0]], reference[dst[0]], mapping, level)
        else:
            c = [[cost(ops[p], reference[q], mapping, level) for q in dst] for p in src]
            ii, jj = linear_sum_assignment(c)
            total += sum(c[i][j] for i, j in zip(ii, jj, strict=True))
    return total


def solve(links, methods, truth, limit=20000):
    src = incidence(links)
    dst = incidence(truth)
    ref = groups(truth, {k: k for k in dst})
    results = {}
    missing = {m for m, op in methods.items() if op is None}
    for m, op in methods.items():
        if m in missing:
            continue
        if set(op) != set(links):
            raise ValueError("Unpaired operations")
        results[m] = {"edits": [len(links) + 1] * 3, "maps": [None] * 3}
    count = 0
    for mapping in nx.algorithms.isomorphism.MultiGraphMatcher(
        src, dst
    ).isomorphisms_iter():
        if count >= limit:
            return {
                "maps": count,
                "limited": 1,
                "methods": {m: {"reason": "unresolved"} for m in methods},
            }
        count += 1
        blocks = groups(links, mapping)
        for m, z in results.items():
            for j, level in enumerate(LEVELS):
                if z["edits"][j] == 0:
                    continue
                v = minimum(methods[m], truth, blocks, ref, mapping, level)
                if v < z["edits"][j]:
                    z["edits"][j] = v
                    z["maps"][j] = dict(mapping)
        if all(z["edits"][-1] == 0 for z in results.values()):
            break
    if not count:
        results = {m: {"reason": "graph"} for m in methods}
    else:
        for z in results.values():
            if z["edits"] != sorted(z["edits"]):
                raise ValueError("Nested match failure")
            z["reason"] = next(
                (k for k, e in zip(LEVELS, z["edits"], strict=True) if e), "possible"
            )
        for m in missing:
            results[m] = {"reason": "missing"}
    return {"maps": count, "limited": 0, "methods": results}


def named(plan, links):
    # compile_actions serializes panel slots in lexical order, including isolated slots.
    # Remove the empty slots in both orders before translating training lookups.
    edges = plan["links"]
    a = sorted({x[0] for s in edges for x in s[:2]})
    b = sorted({x[0] for s in links for x in s})
    rename = dict(zip(a, b, strict=True))
    methods = {}
    for m in ("length", "procedure", "equal"):
        seq = [0] * len(edges) if m == "equal" else plan["codes"][m]
        ops = {}
        for (x, y, _), code in zip(edges, seq, strict=True):
            u, v = [(rename[t], i) for t, i in (x, y)]
            if not code:
                op = ["seam_equal", u, v]
            else:
                kind, side, value = code
                if side not in (0, 1) or kind not in ("gather", "ease"):
                    raise ValueError("Unknown code")
                op = [kind, v if side else u, u if side else v, value]
            ops[pair(u, v)] = op
        if set(ops) != set(links) or len(ops) != len(edges):
            raise ValueError("Wrong port transfer")
        methods[m] = ops
    return methods


def outcome(src, sig, ref):
    draw = src["four_free_draw"]
    first = src["material_grade"]
    before = src["edge_budget_grade"]
    if (
        draw["input"] != {k: sig[k] for k in ORIGINAL}
        or first["input"]["draw"] != sig["draw"]
    ):
        raise ValueError("Mixed inputs")
    truth = expected(*reference(ref))
    paths = []
    for j, (plan, top, key) in enumerate(
        zip(
            src["edge_budget_plans"]["candidates"],
            before["candidates"],
            draw["owners"],
            strict=True,
        )
    ):
        seq = plan["actions"]
        _, pairs = shape(seq)
        links = [pair(a, b) for a, b, _ in pairs]
        if (len(links) == len(truth)) != bool(top["stitches"]):
            raise ValueError("Changed target")
        if not top["stitches"]:
            paths.append(
                {
                    "maps": 0,
                    "limited": 0,
                    "methods": {m: {"reason": "count"} for m in METHODS},
                }
            )
            continue
        raw = (
            draw["entries"][key]
            if key == str(j)
            else block(src["draw"]["drawings"][key])
        )
        validate(raw, seq)
        row = raw["entries"]["separate"]
        d = row["drawing"]
        methods = named(plan, links)
        methods["separate"] = None
        if d["status"] == "ok":
            ops = expand(d["geometry"], row["rules"])
            methods["separate"] = {pair(*op[1:3]): op for op in ops}
        value = solve(links, methods, truth)
        if top["incidence"] and not value["maps"]:
            raise ValueError("Lost isomorphism")
        paths.append(value)
    base = first["scores"]["free"]
    if base["full_rule"] and paths[0]["methods"]["separate"]["reason"] not in (
        "possible",
        "unresolved",
    ):
        raise ValueError("Excluded an actual rule recovery")
    data = before["candidates"]
    return {
        "paths": paths,
        "unseen": before["unseen"],
        "novel": before["novel"],
        "opportunity": bool(
            not data[0]["incidence"] and any(x["incidence"] for x in data)
        ),
        "base_rule": base["full_rule"],
        "base_joint": base["joint"],
    }


def summary(row, m, width):
    seq = [z["methods"][m] for z in row["paths"][:width]]
    reasons = [z["reason"] for z in seq]
    reason = "possible" if "possible" in reasons else max(reasons, key=REASONS.index)
    known = [z["edits"] for z in seq if "edits" in z]
    z = dict.fromkeys(REASONS, 0)
    z[reason] = 1
    z["upper"] = int(reason in ("possible", "unresolved", "missing"))
    z["resolved"] = int(
        bool(known) and not ("unresolved" in reasons or "missing" in reasons)
    )
    if z["resolved"]:
        for j, k in enumerate(LEVELS):
            z["edits_" + k] = min(x[j] for x in known)
    else:
        z.update({"edits_" + k: 0 for k in LEVELS})
    return z


def tables(rows, first):
    counts, delta = [], []
    for s, n in SUPPORT.items():
        g = [r for r in rows if s == "all" or r[s]]
        if not first and len(g) != n:
            raise ValueError("Denominator changed")
        if not g:
            continue
        for width in (1, 4):
            cols = {}
            for m in METHODS:
                vals = [summary(r, m, width) for r in g]
                cols[m] = [v["upper"] for v in vals]
                counts.append(
                    {
                        "support": s,
                        "width": width,
                        "method": m,
                        "n": len(g),
                        **{k: sum(v[k] for v in vals) for k in vals[0]},
                    }
                )
            for m, control in [
                ("separate", "procedure"),
                ("separate", "length"),
                ("separate", "equal"),
                ("procedure", "length"),
                ("separate", "base_rule"),
                ("separate", "base_joint"),
            ]:
                a = cols[m]
                b = cols[control] if control in cols else [r[control] for r in g]
                delta.append(
                    {
                        "support": s,
                        "width": width,
                        "method": m,
                        "control": control,
                        "n": len(g),
                        "both": sum(x * y for x, y in zip(a, b, strict=True)),
                        "gain": sum(x > y for x, y in zip(a, b, strict=True)),
                        "loss": sum(x < y for x, y in zip(a, b, strict=True)),
                    }
                )
    return {"relabel_counts.csv": counts, "relabel_pairs.csv": delta}


def run(root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta, files, origin = sources(root, SOURCES)
    h = digest(paired / "paired.json")
    prior = meta["material_grade"]
    new = meta["four_free_draw"]
    if not (
        prior["paired"] == h == new["paired"]
        and prior["refs"] == digest(refs) == meta["edge_budget_grade"]["refs"]
        and new["spec"] == digest(Path("docs/four-free-plans.md"))
        and new["origin"] == {k: origin[k] for k in ORIGINAL}
        and prior["origin"]["draw"] == origin["draw"]
    ):
        raise ValueError("Study inputs")
    info = {
        "code": digest(Path(__file__)),
        "paired": h,
        "refs": prior["refs"],
        "spec": digest(Path("docs/program-relabeling.md")),
        "origin": origin,
        "modules": prior["modules"],
        "helpers": {
            **prior["helpers"],
            **new["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "grade_four_free",
                    "score_rule_recovery",
                    "compare_visible_repairs",
                )
            ),
        },
    }
    out = root / "relabel_grade"
    if published:
        old, archive = inputs(out, "all", "program_relabeling")
        if old != info:
            raise ValueError("Changed inputs")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", info)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    truth = cohort(paired, refs)
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        src, sig = fetch(root, files, i)
        result = outcome(src, sig, truth[i - 1])
        row = json.loads(compact({"rank": i, "input": sig, "source": stamp, **result}))
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        if published:
            if checked(out, archive, i) != row:
                raise ValueError("Replay drift")
        else:
            record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 50 == 0:
            print("checked", i, flush=True)
    part = "first" if first else "all"
    reports = tables(rows, first)
    if not published:
        finish(out, part, saved.copy(), reports)
    for name, data in reports.items():
        f = out / part / name
        if f.read_bytes() != render(data) or (
            (published) and f.read_bytes() != Path("reports", name).read_bytes()
        ):
            raise ValueError("Table drift")
        saved[part + "/" + name] = digest(f)
        print(name, digest(f))
    if saved != sealed(out, part):
        raise ValueError("Manifest drift")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        mode.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

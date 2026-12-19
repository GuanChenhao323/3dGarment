"""Find the exact address-rearrangement ceiling on immutable Typed Free drawings."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import networkx as nx
from audit_edge_assignment import classify
from audit_ordered_instructions import annotated, match, rings
from audit_sewn_order import incidence
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from edge_assignment_gap import inspect
from grade_typed_links import SUPPORT
from marginal_draw import seal
from match_witness import BUDGET, EPS
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from repeat_typed_grade import ALL
from score_coupled_images import cohort
from score_prefix_beam import compare
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from stitch_topology import structure

from sewable.eval.metrics import match_edges, match_panels
from sewable.gen.stitch_program import compact

SPEC = Path("docs/typed-gap.md")
PRIOR = "25b2359cfc47343d27fbdb1fccb8f1f4ca013a0da967b04deed82909c58ec5d0"
CASES = ("panel", "edge", "tied", "limited")
FIELDS = (
    "preimage",
    "shift",
    "exchange",
    "cyclic",
    "arbitrary",
    "kind",
    "side",
    "full",
    "close",
)


def swap_level(sizes, links, ops, target):
    for u, v in combinations(sizes, 2):
        if sizes[u] != sizes[v]:
            continue

        def replace(x, u=u, v=v):
            return ({u: v, v: u}.get(x[0], x[0]), x[1])

        new = [(replace(a), replace(b), 0) for a, b, _ in links]
        if match(rings(annotated((sizes, new), ops=ops), False), target, fixed=True):
            return True
    return False


def colored(data):
    g = incidence(data)
    nx.set_node_attributes(g, data[0], "size")
    return g


def bound(data, ops, truth, inverse):
    sizes, links = data
    if (
        len(links) != len(truth)
        or not links
        or len(inverse) != len(set(inverse.values()))
    ):
        raise ValueError("Invalid assignment")
    if any(x not in inverse for k in truth for x in k):
        return dict.fromkeys(FIELDS[:-1], 0)
    translated = {
        pair(inverse[a], inverse[b]): (k, inverse[d], v, y)
        for (a, b), (k, d, v, y) in truth.items()
    }
    pulled = (sizes, [(a, b, 0) for a, b in translated])
    free = nx.is_isomorphic(
        colored(data),
        colored(pulled),
        node_match=nx.algorithms.isomorphism.categorical_node_match("size", -1),
    )
    z = dict.fromkeys(FIELDS[:-1], 0)
    z.update(preimage=1, arbitrary=int(free))
    if not free:
        return z
    original = rings(
        annotated((sizes, [(a, b, 0) for a, b, _ in links]), ops=ops), False
    )
    target = rings(annotated(pulled, truth=translated), False)
    level = match(original, target)
    if level:
        shift = bool(match(original, target, fixed=True))
        z.update(
            shift=int(shift),
            exchange=int(shift or swap_level(sizes, links, ops, target)),
            cyclic=1,
            kind=int(level >= 2),
            side=int(level >= 3),
            full=int(level == 4),
        )
    return z


def inverse_map(p, gt, trace):
    assignment = match_panels(p, gt)
    if assignment["unmatched_pred"] or assignment["unmatched_gt"]:
        raise ValueError("Wrong panel counts")
    mapped = {
        (a, i): (b, j)
        for a, b, _ in assignment["pairs"]
        for i, j in match_edges(p.panels[a], gt.panels[b]).items()
    }
    ref = {pair(s.a, s.b) for s in gt.stitches}
    for s, t in zip(p.stitches, trace, strict=True):
        x, y = mapped.get(tuple(s.a)), mapped.get(tuple(s.b))
        k = [list(x), list(y)] if x and y and pair(x, y) in ref else None
        if k != t["gt"]:
            raise ValueError("Changed geometric correspondence")
    return {v: k for k, v in mapped.items()}


def evaluate(ref, d, o, row):
    gt, g = reference(ref)
    truth = expected(gt, g)
    target = structure(json.loads(ref["geometry_text"]))
    out = {}
    cache = {}
    for s in ALL:
        e = d["entries"][d["runs"][s]["original"]]
        u = e["draft"]
        obj = d["drawings"][u]["geometry"]
        data = structure(obj)
        score = row["scores"][s]["original"]
        if score != o["scores"][s]["original"] or not score["valid"]:
            raise ValueError("Different evaluation")
        m = compare(data, target)
        if m["oriented"] != int(row["ordered"][s]["original"] > 0):
            raise ValueError("Changed signed order")
        reason = "complete"
        proof = None
        z = dict.fromkeys(FIELDS, 0)
        if not m["incidence"]:
            if score["complete"]:
                raise ValueError("Complete outside graph")
            reason = (
                "panels"
                if not m["panels"]
                else "stitches"
                if not m["stitches"]
                else "partners"
            )
        elif not score["complete"]:
            if u not in cache:
                p = parse_output(compact(obj), "geometry")[0]
                cache[u] = (
                    inspect(p, gt),
                    inverse_map(p, gt, o["proofs"][u]["initial"]["correspondence"]),
                )
            proof, inv = cache[u]
            reason = classify(
                {"incidence": 1, "complete": 0, "matched": score["matched"]}, proof
            )
            z.update(bound(data, e["rules"], truth, inv))
            z["close"] = int(
                reason != "limited"
                and max(proof["panel_gap"], proof["edge_gap"]) <= BUDGET + EPS
            )
        out[s] = {"shape": m, "reason": reason, "proof": proof, "bound": z}
    return out


def tables(rows, first):
    scores = []
    reasons = ("panels", "stitches", "partners", "complete", *CASES)
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Changed cohort")
        if not g:
            continue
        for seed in ALL:
            for label in ("all", "ordered", "other"):
                selected = [
                    r["runs"][seed]
                    for r in g
                    if label == "all"
                    or r["runs"][seed]["shape"]["oriented"] == int(label == "ordered")
                ]
                counts = {k: sum(v["reason"] == k for v in selected) for k in reasons}
                if sum(counts.values()) != len(selected):
                    raise ValueError("Lost draft")
                signs = {
                    k: sum(v["shape"][k] for v in selected)
                    for k in ("both", "incidence", "sewn_order", "oriented", "exact")
                }
                totals = {k: sum(v["bound"][k] for v in selected) for k in FIELDS}
                scores.append(
                    dict(
                        support=tag,
                        seed=seed,
                        stratum=label,
                        n=len(selected),
                        **signs,
                        **counts,
                        **totals,
                    )
                )
    return {"typedgap_scores.csv": scores}


def run(root, paired, refs, first, published):
    private(root)
    names = {
        "forest_patterns": "draw_forest_programs",
        "forest_verification": "grade_forest_programs",
        "interval_verification": "grade_interval_programs",
    }
    src = {k: inputs(root / k, "all", v) for k, v in names.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    meta = src["interval_verification"][0]
    if not (
        hashes["interval_verification"] == PRIOR
        and meta["paired"] == digest(paired / "paired.json")
        and meta["refs"] == digest(refs)
        and all(meta["inputs"][k] == hashes[k] for k in list(names)[:2])
    ):
        raise ValueError("Wrong cohort")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *names.values(),
                "audit_ordered_instructions",
                "audit_sewn_order",
                "edge_assignment_gap",
                "audit_edge_assignment",
                "match_witness",
                "score_rule_recovery",
                "score_coupled_images",
                "score_stitch_program",
                "marginal_draw",
            )
        ),
        "plan": digest(SPEC),
        "inputs": hashes,
        "paired": meta["paired"],
        "refs": meta["refs"],
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        ids = {k: f[name] for k, (_, f) in src.items()}
        d, o, prev = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if any(prev["input"][k] != ids[k] for k in list(names)[:2]):
            raise ValueError("Changed inputs")
        runs = evaluate(truth[i - 1], d, o, prev)
        rows.append(
            {
                "rank": i,
                "input": ids,
                "runs": runs,
                "unseen": prev["unseen"],
                "novel": prev["novel"],
            }
        )
    # Edge witnesses contain tuples, serialized as JSON arrays by seal.
    rows = json.loads(compact(rows))
    out = root / "typed_gap_v2"
    data = tables(rows, first)
    if not published:
        seal(out, stamp, rows, first, data)
    part = "first" if first else "all"
    m, files = inputs(out, part, Path(__file__).stem)
    if stamp != m or any(
        checked(out, files, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different evaluation")
    for k, t in data.items():
        path = out / part / k
        if (
            path.read_bytes() != render(t)
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

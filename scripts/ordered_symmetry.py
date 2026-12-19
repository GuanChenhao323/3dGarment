"""Test ordered isomorphism of reference seam components on displaced assignments."""

import argparse
import itertools
from pathlib import Path

import numpy as np
from agreed_rematching import optimum, rematch
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_agreed_values import DRAWS
from paired8_transfer import load_sources, parse_output, private, reconstruct, reference
from paired_program_peers import archive
from predict_stitch_program import digest
from score_rule_recovery import expected
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.eval.metrics import match_edges

PLAN = Path("docs/ordered-seam-symmetry.md")
PARENT = "9d28e2feb671c250d3d10ceb047cc3399e1e0835a7d6e331911f861106f13fa5"
LEVELS = ("adjacency", "flip", "kind", "donor", "value", "length")


def component(next_edge, mate, attrs, source, destination):
    """A marked edge fixes every successor and mate, so no branch is free."""
    forward = {}
    reverse = {}
    agreement = dict.fromkeys(LEVELS, True)
    stack = list(zip(source, destination, strict=True))
    while stack:
        a, b = stack.pop()
        if a in forward or b in reverse:
            if forward.get(a) != b or reverse.get(b) != a:
                return dict.fromkeys(LEVELS, False)
            continue
        forward[a] = b
        reverse[b] = a
        if (a in mate) != (b in mate):
            return dict.fromkeys(LEVELS, False)
        stack.append((next_edge[a], next_edge[b]))
        if a in mate:
            stack.append((mate[a], mate[b]))
        for field, x, y in zip(LEVELS[1:], attrs[a], attrs[b], strict=True):
            agreement[field] &= bool(
                abs(x - y) <= 1e-6 if field == "length" else x == y
            )
    for left, right in itertools.pairwise(LEVELS):
        agreement[right] &= agreement[left]
    return agreement


def structure(gt, truth):
    labels = expected(gt, truth)
    successor = {}
    mate = {}
    attrs = {}
    for name, p in gt.panels.items():
        if not p.is_loop():
            raise ValueError("Broken cycle")
        for i, e in enumerate(p.edges):
            successor[name, i] = (name, (i + 1) % len(p.edges))
            attrs[name, i] = (None, None, None, None, float(e.length()))
    for s in gt.stitches:
        kind, donor, value, _ = labels[pair(s.a, s.b)]
        a, b = tuple(s.a), tuple(s.b)
        if a == b or a in mate or b in mate:
            raise ValueError("Repeated edge")
        for u, v in ((a, b), (b, a)):
            mate[u] = v
            attrs[u] = (
                bool(s.flip),
                kind,
                None if kind == "seam_equal" else u == donor,
                value,
                attrs[u][-1],
            )
    return successor, mate, attrs


def force(cost, must):
    must = sorted(set(must))
    a, b = zip(*must, strict=True)
    if len(set(a)) != len(a) or len(set(b)) != len(b):
        raise ValueError("Conflicting assignment")
    rows = [k for k in range(cost.shape[0]) if k not in a]
    cols = [k for k in range(cost.shape[1]) if k not in b]
    _, rest = optimum(cost[np.ix_(rows, cols)])
    out = must + [(rows[i], cols[j]) for i, j in rest]
    gap = float(sum(cost[i, j] for i, j in out) - optimum(cost)[0])
    if gap < -1e-8 or len(out) != min(cost.shape):
        raise ValueError("Invalid constrained assignment")
    return dict(out), max(0.0, gap)


def analyze(events, draw, grade, proposal, text, ref):
    if not events:
        return []
    base = parse_output(text, "program")[0]
    variants = draw["drawings"]["program"]["variants"]
    gt, graph = reference(ref)
    program = structure(gt, graph)
    initial = grade["proof"]["program"]["initial"]
    output = []
    for loser in ("P", "X"):
        selected = [e for e in events if e["winner"] != loser]
        if not selected:
            continue
        use = "procedure" if loser == "P" else proposal["use"]
        p, ops = reconstruct(
            base, {"new": proposal["solution"]} if use == "new" else variants, use
        )
        proposed = {pair(*op[1:3]): op for op in ops}
        check = rematch(p, gt, graph)
        inv = {v: k for k, v in check["target"].items()}
        mapped = {
            pair(*link["gt"]): link["stitch"] for link in check["after"] if link["gt"]
        }
        for e in selected:
            j = e["index"]
            s = p.stitches[j]
            old = [tuple(r) for r in initial[j]["gt"]]
            link = check["after"][j]
            if initial[j]["type"] != "seam_equal" or link["gt"] == initial[j]["gt"]:
                raise ValueError("Wrong switch")
            fixed = [
                (check["source"][u[0]], check["target"][v[0]])
                for u, v in zip((s.a, s.b), old, strict=True)
            ]
            assignment, gap = force(check["cost"], fixed)
            if abs(gap - (e["penalty"] or 0)) > 1e-8:
                raise ValueError("Penalty mismatch")
            restored = []
            for name, idx in (s.a, s.b):
                dest = inv[assignment[check["source"][name]]]
                restored.append(
                    (dest, match_edges(p.panels[name], gt.panels[dest]).get(idx))
                )
            key = pair(*old)
            k = mapped.get(key)
            if e["kept"] != (k is not None):
                raise ValueError("Changed target recovery")
            proposed_equal = False
            correct = False
            if k is not None:
                other = p.stitches[k]
                op = proposed[pair(other.a, other.b)]
                proposed_equal = op[0] == "seam_equal"
                correct = bool(proposed_equal and residual(p, op) <= 3)
            symmetry = (
                component(*program, old, [tuple(r) for r in link["gt"]])
                if link["gt"]
                else dict.fromkeys(LEVELS, False)
            )
            output.append(
                {
                    "index": j,
                    "loser": loser,
                    "scope": (
                        "edge"
                        if not e["panel"]
                        else "tie"
                        if gap <= 1e-8
                        else "positive"
                    ),
                    "restored": restored == old,
                    "matched": link["gt"] is not None,
                    "equal": bool(link["gt"] and link["type"] == "seam_equal"),
                    **symmetry,
                    "target": k is not None,
                    "target_equal": proposed_equal,
                    "target_pass": correct,
                }
            )
    return output


def tables(rows):
    out = []
    for group, n in (("all", 200), ("tie", 41), ("positive", 158), ("edge", 1)):
        for loser in ("both", "X", "P"):
            groups = [
                [
                    e
                    for e in r["events"]
                    if (group == "all" or e["scope"] == group)
                    and (loser == "both" or e["loser"] == loser)
                ]
                for r in rows
            ]
            events = [v for g in groups for v in g]
            if loser == "both" and len(events) != n:
                raise ValueError("Different cohort")
            out.append(
                {
                    "group": group,
                    "loser": loser,
                    "n": len(events),
                    "designs": sum(bool(g) for g in groups),
                    **{
                        k: sum(e[k] for e in events)
                        for k in (
                            "restored",
                            "matched",
                            "equal",
                            *LEVELS,
                            "target",
                            "target_equal",
                            "target_pass",
                        )
                    },
                }
            )
    return {"ordered_symmetry.csv": out}


def run(val, adr, refs, root, first, published):
    private(root)
    out = root / "ordered_symmetry"
    pred = root / "agreed_values"
    base = root / "agreed_rematching"
    hashes, source, _, _, texts, truth = load_sources(val, adr, refs)
    if (
        digest(pred / "all/done.json") != DRAWS
        or digest(base / "all/done.json") != PARENT
    ):
        raise ValueError("Archive drift")
    _, pi = inputs(pred, "all", "project_agreed_values")
    _, bi = inputs(base, "all", "agreed_rematching")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "inputs": hashes,
        "refs": digest(refs),
        "draws": DRAWS,
        "base": PARENT,
        "helpers": signature(
            (
                "agreed_rematching",
                "paired8_transfer",
                "paired_program_peers",
                "score_rule_recovery",
                "repair_rectangular_panels",
                "score_stitch_program",
            )
        ),
        "modules": {
            k: digest(Path("sewable/eval", k + ".py"))
            for k in ("metrics", "sewability")
        },
    }

    def one(i, name):
        d, g, sig = source(i)
        rec = checked(pred, pi, i)
        row = checked(base, bi, i)
        if row["input"][0] != pi[name] or sig["draw8"] != rec["input"]:
            raise ValueError("Unpaired inputs")
        return {
            "input": [pi[name], bi[name]],
            "events": analyze(
                row["events"], d, g, rec, texts["program"][i - 1], truth[i - 1]
            ),
        }

    if published:
        old, index = inputs(out, "all", Path(__file__).stem)
        if stamp != old:
            raise ValueError("Protocol drift")
        rows = [checked(out, index, i) for i in range(1, 501)]
        for k, table in tables(rows).items():
            if any(
                p.read_bytes() != render(table)
                for p in (out / "all" / k, Path("reports", k))
            ):
                raise ValueError("Public table drift")
    else:
        archive(out, stamp, first, one, tables)
    path = out / ("first" if first else "all")
    for p in sorted(path.glob("*.csv")):
        print(p.name, digest(p))
    print(digest(path / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))

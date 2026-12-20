"""Upper bounds for fixed partners under arbitrary bijective panel and edge assignments."""

import argparse
from collections import Counter
from pathlib import Path

import networkx as nx
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from execute_local_shape_prior import BLIND, GRADE, SEED
from grade_typed_links import SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import reference

from sewable.gen.stitch_program import expand

LEVELS = (
    "stitch_count",
    "panel_count",
    "degree",
    "incidence",
    "operation",
    "donor",
    "amount",
    "compatible",
)


def incidence(items):
    g = nx.Graph()
    degree = Counter()
    used = set()
    for j, (a, b, kind, value, length) in enumerate(items):
        if a == b or used.intersection((a, b)):
            raise ValueError("Repeated sewn edge")
        used.update([a, b])
        u, v = a[0], b[0]
        degree.update([u, v])
        g.add_node(j, kind=kind, value=value, length=length)
        for p in sorted({u, v}):
            if not isinstance(p, str):
                raise TypeError("String panel names required")
            g.add_node(p, kind="panel")
            g.add_edge(j, p, donor=kind != "seam_equal" and p == u and u != v)
    return g, sorted(degree.values())


def first_failure(src, ref):
    if len(src) != len(ref):
        return "stitch_count"
    a, da = incidence(src)
    b, db = incidence(ref)
    if len(da) != len(db):
        return "panel_count"
    if da != db:
        return "degree"
    for k in (3, 4, 5, 6):

        def test(x, y, k=k):
            if x["kind"] == "panel" or y["kind"] == "panel":
                return x["kind"] == y["kind"]
            if k < 4:
                return True
            if x["kind"] != y["kind"]:
                return False
            if k < 6:
                return True
            # The incidence edges check which mapped panel donates. A self stitch
            # can swap its edges freely in this relaxation.
            return bool(
                agreement(
                    y["kind"],
                    y["value"],
                    y["length"],
                    [x["kind"], (), (), x["value"]],
                    (),
                ).get("three")
            )

        edges = (
            nx.algorithms.isomorphism.categorical_edge_match("donor", False)
            if k >= 5
            else None
        )
        if not nx.is_isomorphic(a, b, node_match=test, edge_match=edges):
            return LEVELS[k]
    return "compatible"


def run(root, paired, refs, published):
    private(root)
    files = []
    for k, script, h in (BLIND[0], GRADE):
        if digest(root / k / "all/done.json") != h:
            raise ValueError("Source drift")
        files.append(inputs(root / k, "all", script)[1])
    rows = []
    for i, x in enumerate(cohort(paired, refs), 1):
        d, b = [
            checked(root / k, f, i)
            for k, f in zip((BLIND[0][0], GRADE[0]), files, strict=True)
        ]
        if b["input"][0] != files[0][f"case_{i:03d}.json"]:
            raise ValueError("Mixed inputs")
        gt, graph = reference(x)
        t = expected(gt, graph)
        ref = []
        for (a, c), (kind, u, v, length) in t.items():
            ref.append((u, c if a == u else a, kind, v, length))
        e = d["entries"][d["runs"][SEED]["original"]]
        obj = d["drawings"][e["draft"]]["geometry"]
        ops = expand(obj, e["rules"])
        src = [
            (tuple(op[1]), tuple(op[2]), op[0], op[3] if len(op) > 3 else None, None)
            for op in ops
        ]
        key = first_failure(src, ref)
        level = LEVELS.index(key)
        for s in b["scores"].values():
            if (
                (s["complete"] and level < 4)
                or (s["full_side"] and level < 6)
                or (s["full_rule"] and level < 7)
            ):
                raise ValueError("Observed match exceeded relaxation")
        rows.append(
            {
                "unseen": b["unseen"],
                "novel": b["novel"],
                "status": key,
                **{f: b["scores"]["role"][f] for f in ("complete", "full_rule")},
                "delta": len(src) - len(ref),
            }
        )
    out = []
    for tag, n in SUPPORT.items():
        group = [r for r in rows if tag == "all" or r[tag]]
        if len(group) != n:
            raise ValueError("Denominator")
        for selection in ("all", "incomplete", "complete"):
            z = [
                r
                for r in group
                if selection == "all" or r["complete"] == int(selection == "complete")
            ]
            counts = Counter(r["status"] for r in z)
            out.append(
                {
                    "subset": tag,
                    "selection": selection,
                    "n": len(z),
                    **{k: counts[k] for k in LEVELS},
                    "too_few": sum(r["delta"] < 0 for r in z),
                    "too_many": sum(r["delta"] > 0 for r in z),
                    "observed_full": sum(r["full_rule"] for r in z),
                }
            )
    data = render(out)
    name = "shapeexec_limits.csv"
    f = root / "shape_execution_report/all" / name
    if not published and not f.exists():
        with f.open("xb") as stream:
            stream.write(data)
    if (
        f.read_bytes() != data
        or published
        and (Path("reports") / name).read_bytes() != data
    ):
        raise ValueError("Changed limits")
    print(name, digest(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

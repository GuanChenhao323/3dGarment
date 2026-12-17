"""Separate changes in panel adjacency, self-stitches and neighbor multiplicity."""

import argparse
from pathlib import Path

import networkx as nx
from audit_sewn_order import sewn
from check_plan_evidence import render
from check_slot_incidence import graph, isomorphic, reference, trace
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_redraw import CROSS
from marginal_draw import seal
from paired_runs import reduce_runs
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from seam_fragments import signature

SOURCES = {
    "cross_generator": "cross_generator_coverage",
    "plans": "plan_conditional_links",
    "redraw_drafts": "redraw_drafts",
    "topology": "grade_conditional_links",
}
ARMS = ("menu", "geometry", "program")
REASONS = (
    "rejected",
    "unsupported",
    "panels",
    "neighbors",
    "parallel",
    "loops",
    "either",
    "both",
    "correct",
)


def adjacency(data):
    g = graph(data)
    for p in list(g):
        g.nodes[p]["loops"] = g[p][p]["count"] if g.has_edge(p, p) else 0
        if g.has_edge(p, p):
            g.remove_edge(p, p)
    return g


def classify(a, b):
    if len(a) != len(b):
        return "panels"
    if not nx.is_isomorphic(a, b):
        return "neighbors"
    nm = nx.algorithms.isomorphism.categorical_node_match("loops", 0)
    em = nx.algorithms.isomorphism.categorical_edge_match("count", 0)
    if nx.is_isomorphic(a, b, node_match=nm, edge_match=em):
        return "correct"
    change_neighbor_count = nx.is_isomorphic(a, b, node_match=nm)
    change_self = nx.is_isomorphic(a, b, edge_match=em)
    return {
        (True, False): "parallel",
        (False, True): "loops",
        (True, True): "either",
        (False, False): "both",
    }[change_neighbor_count, change_self]


def measure(pred, target, old, status):
    if pred is None:
        if (
            status not in ("rejected", "unsupported")
            or status == "rejected"
            and any(old.values())
        ):
            raise ValueError("Wrong rejection")
        return {"reason": status, "delta": 0, "contracted": 0, "order": 0}
    reason = classify(adjacency(pred), adjacency(target))
    if (reason == "correct") != bool(old["incidence"]) or status != "ok":
        raise ValueError("Changed multigraph")
    u, v = [reduce_runs(z)[0] for z in (pred, target)]
    same = int(isomorphic(graph(u), graph(v)))
    order = int(sewn(u, True) == sewn(v, True))
    if order > same or same and reason in ("panels", "neighbors"):
        raise ValueError("Changed neighborhood")
    return {
        "reason": reason,
        "delta": len(pred[1]) - len(target[1]),
        "contracted": same,
        "order": order,
    }


def decision(counts):
    n = sum(counts[k] for k in ("neighbors", "parallel", "loops", "either", "both"))
    p = counts["parallel"] + counts["either"]
    s = counts["loops"] + counts["either"]
    choice = "presence"
    if n and 2 * max(p, s) >= n:
        choice = "multiplicity" if p >= s else "loops"
    return {"wrong": n, "parallel_possible": p, "self_possible": s, "next": choice}


def tables(rows):
    counts = []
    overlap = []
    for tag, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(g) != n:
            raise ValueError("Wrong support")
        for k in ARMS:
            for j in REASONS:
                v = [r[k] for r in g if r[k]["reason"] == j]
                counts.append(
                    {
                        "support": tag,
                        "method": k,
                        "reason": j,
                        "n": len(v),
                        "under": sum(z["delta"] < 0 for z in v),
                        "over": sum(z["delta"] > 0 for z in v),
                        "contracted": sum(z["contracted"] for z in v),
                        "order": sum(z["order"] for z in v),
                    }
                )
        for j in REASONS[2:]:
            cases = [r for r in g if r["menu"]["reason"] == j]

            def tally(opts, cases=cases):
                return sum(any(r[k]["reason"] in opts for k in ARMS[1:]) for r in cases)

            overlap.append(
                {
                    "support": tag,
                    "reason": j,
                    "n": len(cases),
                    "same_failure_both": sum(
                        r["geometry"]["reason"] == r["program"]["reason"] == j
                        for r in cases
                    )
                    if j != "correct"
                    else 0,
                    "parallel_possible": tally(("parallel", "either")),
                    "self_possible": tally(("loops", "either")),
                    "correct": tally(("correct",)),
                }
            )
    d = decision(
        {
            r["reason"]: r["n"]
            for r in counts
            if r["support"] == "all" and r["method"] == "menu"
        }
    )
    if d["wrong"] != 93:
        raise ValueError("Changed cohort")
    return {
        "multiplicity_scores.csv": counts,
        "multiplicity_overlap.csv": overlap,
        "multiplicity_decision.csv": [d],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    if not (
        hashes["cross_generator"] == CROSS
        and hashes["plans"] == src["redraw_drafts"][0]["sources"]["plans"]
        and hashes["topology"] == src["cross_generator"][0]["sources"]["topology"]
        and src["plans"][0]["paired"] == digest(paired / "paired.json")
        and src["topology"][0]["refs"] == digest(refs)
        and hashes["redraw_drafts"]
        == "bda5fdecddf01506a39b4305f7ee23147906438168546edc83c55f15abf1f4ea"
    ):
        raise ValueError("Stale input")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": hashes,
        "plan": digest(Path("docs/seam-multiplicity.md")),
        "helpers": signature(
            (
                *SOURCES.values(),
                "grade_redraw",
                "audit_sewn_order",
                "check_slot_incidence",
                "paired_runs",
                "stitch_topology",
                "score_coupled_images",
                "marginal_draw",
                "draw_port_stream",
                "compare_vertex_transfer",
                "check_plan_evidence",
            )
        ),
    }
    out = root / "seam_multiplicity"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Drift")
        print("Verified multiplicity counts")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        c, p, r, t = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            c["input"]["topology"] == sig["topology"]
            and r["input"]["plans"] == t["input"][0] == sig["plans"]
        ):
            raise ValueError("Different image")
        target = reference(truth[i - 1]["geometry_text"])
        data = {}
        for k, v in {"menu": p["plans"]["joint"], **r["records"]}.items():
            tokens = v.get("actions")
            data[k] = measure(
                trace(tokens) if tokens else None,
                target,
                c["scores"][k],
                "ok" if k == "menu" else v["status"],
            )
        rows.append(
            {
                "rank": i,
                "input": sig,
                "unseen": c["unseen"],
                "novel": c["novel"],
                **data,
            }
        )
    summary = {} if first else tables(rows)
    seal(out, stamp, rows, first, summary)
    if not first:
        print(render(summary["multiplicity_decision.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

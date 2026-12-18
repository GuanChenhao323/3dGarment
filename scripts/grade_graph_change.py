"""Audit post-hoc graph-change decisions against previously sealed geometry scores."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from contact_graph_change import GATES, PLAN, POLICIES
from draw_port_stream import checked
from predict_stitch_program import digest
from summarize_contact_swap import RULES, SUPPORT, graph, paired, score, verify

LOCK = "a8337c6d523707003748094f41bd1063ad41e334b1c22d8d1ae11b0daa00435e"
FIELDS = (
    "compatible",
    "incidence",
    "exact",
    "complete",
    "t2",
    "verified",
    "joint",
    "iou_ppm",
    "f1_ppm",
)
COMP = ("t2", "verified", "joint")


def pick(r, m, k):
    return m if r["gates"][m][k] else "host"


def get(r, m, k, rule, d):
    a = pick(r, m, k)
    if d in ("compatible", "incidence", "exact"):
        return graph(r, "program", a)[d]
    return score(r, a, rule)[d]


def contrast(r, m, k, control, d):
    rule, gate = k.split("_")
    alt, c = control.split("_")
    delta = get(r, m, gate, rule, d) - get(r, m, c, alt, d)
    return delta / (1e6 if d.endswith("_ppm") else 1)


def gains(rows, m, k, rule):
    hits = []
    for field in ("verified", "joint"):
        for sign in (1, -1):
            group = [
                r
                for r in rows
                if get(r, m, k, rule, field) - get(r, m, "keep", rule, field) == sign
            ]
            hits.append(
                {
                    "mode": m,
                    "gate": k,
                    "policy": rule,
                    "field": field,
                    "change": sign,
                    "n": len(group),
                    "host_graph": sum(
                        graph(r, "program", "host")["compatible"] for r in group
                    ),
                    "donor_graph": sum(r["donor"]["compatible"] for r in group),
                    "neither": sum(
                        not (
                            graph(r, "program", "host")["compatible"]
                            or r["donor"]["compatible"]
                        )
                        for r in group
                    ),
                    "nonmodal": sum(r["nonmodal"] for r in group),
                    "novel": sum(r["novel"] for r in group),
                }
            )
    return hits


def tables(rows):
    out = []
    turnover = []
    for tag, n in SUPPORT.items():
        subset = [r for r in rows if tag == "all" or r[tag]]
        if len(subset) != n:
            raise ValueError("Changed cohort")
        for m in POLICIES:
            for k in GATES:
                for rule in RULES:
                    scores = [score(r, pick(r, m, k), rule) for r in subset]
                    metrics = {
                        d: sum(s[d] for s in scores)
                        for d in (
                            "generation_rejected",
                            "n_pred",
                            "matched",
                            "t1_fail",
                            "repair",
                            "harm",
                            "full_rule",
                            "own",
                            *FIELDS[3:],
                        )
                    }
                    for d in ("iou_ppm", "f1_ppm"):
                        metrics[d] = round(metrics[d] / n)
                    out.append(
                        {
                            "support": tag,
                            "mode": m,
                            "gate": k,
                            "policy": rule,
                            "n": n,
                            "edits": sum(r["gates"][m][k] for r in subset),
                            **{
                                d: sum(get(r, m, k, rule, d) for r in subset)
                                for d in FIELDS[:3]
                            },
                            **metrics,
                        }
                    )
                    if tag == "all" and (rule == "emitted" or k == "graph"):
                        turnover.extend(gains(subset, m, k, rule))
    keys = [
        (m, rule + "_graph", rule + "_keep", d)
        for m in POLICIES
        for rule in RULES
        for d in COMP
    ]
    keys.extend(
        ("free", "emitted_graph", "emitted_" + k, d)
        for k in ("always", "contacts", "count", "sizes")
        for d in FIELDS
    )
    keys.extend(
        ("free", "emitted_graph", rule + "_graph", d)
        for rule in RULES[1:]
        for d in COMP
    )
    keys.extend(
        ("free", "emitted_graph", "emitted_keep", d) for d in FIELDS if d not in COMP
    )
    return {
        "replacement_gates.csv": out,
        "replacement_gains.csv": turnover,
        "replacement_pairs.csv": paired(rows, keys, contrast),
    }


def run(root, lookup, published):
    if not root.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private archives only")
    gate = root / "contact_gate"
    meta, idx = inputs(gate, "all", "contact_graph_change")
    if digest(gate / "all/done.json") != LOCK or meta["plan"] != digest(PLAN):
        raise ValueError("Selection changed")
    rows = verify(root, lookup)
    for r in rows:
        z = checked(gate, idx, r["rank"])
        if z["input"] != r["input"][0]:
            raise ValueError("Unpaired")
        r["gates"] = z["gates"]
        for m, b in r["gates"].items():
            if not (
                b["count"] <= b["sizes"] <= b["graph"] <= b["always"]
                and b["always"] == graph(r, "program", m)["changed"]
                and b["contacts"] == graph(r, "program", m)["contact"]
            ):
                raise ValueError("Edit mismatch")
            if (
                not b["graph"]
                and graph(r, "program", m)["compatible"]
                != graph(r, "program", "host")["compatible"]
            ):
                raise ValueError("Isomorphism conflict")
    out = root / "contact_summary"
    for k, v in tables(rows).items():
        data = render(v)
        path = out / k
        if not path.exists() and not published:
            with path.open("xb") as f:
                f.write(data)
        if (
            path.read_bytes() != data
            or published
            and (Path("reports") / k).read_bytes() != data
        ):
            raise ValueError("Stale comparison")
        print(k, digest(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("lookup", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

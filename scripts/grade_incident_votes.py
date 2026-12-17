"""Grade sealed neighbor selections with rejections retained."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_second_choice import SIZES
from grade_typed_links import METRICS
from incident_votes import BASE, RULES
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import structure

GRADE = "0daedd8d854a292bf905a4b714b1c3ef6fdac179fadde38eb46c849ab95fde07"
METHODS = ("sum", *RULES)


def tables(rows):
    results = []
    for tag, n in SIZES.items():
        g = [r["scores"] for r in rows if tag in r["tags"]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Wrong denominator")
        for k in METHODS:
            counts = {
                m: sum(r[k][m] for r in g) for m in (*METRICS, "infeasible", "limit")
            }
            if counts["valid"] + counts["infeasible"] + counts["limit"] != len(g):
                raise ValueError("Missing cases")
            gains = sum(r[k]["incidence"] > r["filter"]["incidence"] for r in g)
            losses = sum(r[k]["incidence"] < r["filter"]["incidence"] for r in g)
            results.append(
                dict(support=tag, method=k, n=len(g), **counts, gain=gains, loss=losses)
            )
    output = {"incident_votes.csv": results}
    if len(rows) == 500:
        idx = {(r["support"], r["method"]): r for r in results}
        gates = []
        for k in ("separate", "joint"):
            for c in ("sum", "filter"):
                a = idx["novel", k]["incidence"] - idx["novel", c]["incidence"]
                b = idx["novel", k]["oriented"] - idx["novel", c]["oriented"]
                d = idx["all", k]["exact"] - idx["all", c]["exact"]
                gates.append(
                    {
                        "method": k,
                        "control": c,
                        "novel": a,
                        "oriented": b,
                        "exact": d,
                        "passed": int(a >= 3 and b > 0 and d >= -5),
                    }
                )
        output["incident_vote_gates.csv"] = gates
    return output


def run(root, paired, refs, first, published):
    private(root)
    p = root / "incident_votes"
    q = root / "second_grade"
    a, ai = inputs(p, "all", "incident_votes")
    b, bi = inputs(q, "all", "grade_second_choice")
    if not (
        a["base"] == BASE == b["archives"][0]
        and a["paired"] == digest(paired / "paired.json")
        and digest(q / "all/done.json") == GRADE
        and a["plan"] == digest(Path("docs/incident-votes.md"))
    ):
        raise ValueError("Changed archive")
    c, _ = inputs(root / "local_recombination", "all", "measure_recombination")
    if b["archives"][2] != digest(root / "local_recombination/all/done.json") or c[
        "refs"
    ] != digest(refs):
        raise ValueError("Changed reference")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": a["plan"],
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature(("grade_second_choice", "incident_votes")),
        },
        "predictions": digest(p / "all/done.json"),
        "grade": GRADE,
    }
    out = root / "incident_vote_grade"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Stale grade")
        for name, t in tables([checked(out, f, i) for i in range(1, 501)]).items():
            if (
                render(t) != (out / "all" / name).read_bytes()
                or render(t) != (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Verified incident votes")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        v = checked(p, ai, i)
        old = checked(q, bi, i)
        if v["baseline"] != old["input"][0]:
            raise ValueError("Changed order")
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        scores = {"sum": {k: old["scores"]["sum"][k] for k in METRICS}}
        scores["sum"].update(infeasible=0, limit=0)
        for k in RULES:
            plan = v["plans"][k]
            raw = compare(shape(plan["actions"]) if "actions" in plan else None, target)
            scores[k] = {m: raw[m] for m in METRICS}
            scores[k].update(
                {m: int(plan.get("failure") == m) for m in ("infeasible", "limit")}
            )
        rows.append(
            {
                "rank": i,
                "input": [ai[name], bi[name]],
                "tags": old["tags"],
                "scores": scores,
            }
        )
    data = tables(rows)
    seal(out, meta, rows, first, data)
    for t in data.values():
        print(render(t).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

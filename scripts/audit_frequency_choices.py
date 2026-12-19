"""Attribute realized changes and measure opportunity within the four sealed alternatives."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from decode_structural_frequency import ARMS, POLICIES
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from repeat_typed_grade import ALL
from seam_fragments import signature

METRICS = ("panels", "stitches", "both", "incidence", "oriented", "exact", "named")
TYPES = ("panels", "partners", "multiplicity", "detail", "unchanged")


def reason(z):
    if not z["valid"]:
        raise ValueError("Incomplete candidate")
    if z["panel_add"] or z["panel_drop"]:
        return "panels"
    if z["pair_add"] or z["pair_drop"]:
        return "partners"
    if z["parallel_change"]:
        return "multiplicity"
    if z["degree_change"]:
        raise ValueError("Impossible degree change")
    return "detail" if z["changed"] else "unchanged"


def inspect(scores):
    first = scores["base"]
    second = scores["count"]
    if set(scores) != set(POLICIES):
        raise ValueError("Incomplete menu")
    counts = {k + "_base": first[k] for k in METRICS}
    counts.update({k + "_best": max(z[k] for z in scores.values()) for k in METRICS})
    counts["both_added"] = int(
        any(z["incidence"] and z["named"] for z in scores.values())
        and not first["incidence"]
    )
    counts["kept_named"] = int(
        any(z["incidence"] and z["named"] >= first["named"] for z in scores.values())
        and not first["incidence"]
    )
    movement = {"cause": reason(second)}
    for k in METRICS:
        movement[k + "_gain"] = int(second[k] > first[k])
        movement[k + "_loss"] = int(second[k] < first[k])
    for k in ("panel_abs", "stitch_abs", "panel_signed", "stitch_signed"):
        movement[k] = second[k] - first[k]
    return {"counts": counts, "change": movement}


def tables(rows, first):
    causes = []
    opportunity = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and n != len(g):
            raise ValueError("Different cohort")
        if not g:
            continue
        for a in ARMS:
            for s in ALL:
                key = {"support": tag, "arm": a, "seed": s, "n": len(g)}
                blocks = [r["runs"][s][a] for r in g]
                changes = [r["change"] for r in blocks]
                for cause in TYPES:
                    z = [x for x in changes if x["cause"] == cause]
                    causes.append(
                        {
                            **key,
                            "cause": cause,
                            "cases": len(z),
                            **{
                                k: sum(x[k] for x in z)
                                for k in changes[0]
                                if k != "cause"
                            },
                        }
                    )
                opportunity.append(
                    {
                        **key,
                        **{
                            k: sum(r["counts"][k] for r in blocks)
                            for k in blocks[0]["counts"]
                        },
                    }
                )
    return {"freqaudit_changes.csv": causes, "freqaudit_ceiling.csv": opportunity}


def run(root, first, published):
    private(root)
    src = root / "frequency_grade"
    m, idx = inputs(src, "all", "grade_structural_frequency")
    out = root / "frequency_audit"
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "decode_structural_frequency",
                "grade_structural_frequency",
                "marginal_draw",
                "direct_gather_mode",
            )
        ),
        "origin": digest(src / "all/done.json"),
        "plan": m["plan"],
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        r = checked(src, idx, i)
        rows.append(
            {
                "rank": i,
                "input": idx[f"case_{i:03d}.json"],
                "unseen": r["unseen"],
                "novel": r["novel"],
                "runs": {s: {a: inspect(r["runs"][s][a]) for a in ARMS} for s in ALL},
            }
        )
    part = "first" if first else "all"
    data = tables(rows, first)
    if not published:
        seal(out, meta, rows, first, data)
    old, files = inputs(out, part, Path(__file__).stem)
    if old != meta:
        raise ValueError("Changed experiment")
    for row in rows:
        if {**row, "source": digest(out / "protocol.json")} != checked(
            out, files, row["rank"]
        ):
            raise ValueError("Changed record")
    for k, v in data.items():
        p = out / part / k
        if (
            render(v) != p.read_bytes()
            or published
            and Path("reports", k).read_bytes() != render(v)
        ):
            raise ValueError("Changed summary")
        print(k, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

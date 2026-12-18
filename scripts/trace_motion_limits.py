"""Account for changes in retained joint success before and after regrading."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_motion_limits import KINDS, STAGES
from plan_conditional_links import private
from predict_motion_limits import ARMS
from predict_stitch_program import digest, record_json
from seam_fragments import signature


def state(row, arm, policy):
    s = row["scores"][arm][policy]
    if not s["joint"]:
        return "analytic"
    data = row["proof"][s["proof"]]["conversion"]
    if any(not data[k]["structural"] for k in STAGES):
        reason = "invalid"
    else:
        a, b = [bool(data[k]["bad"] or data[k]["own_bad"]) for k in STAGES]
        reason = ("both" if b else "dxf") if a else ("mesh" if b else "pass")
    if (reason == "pass") != bool(s["retained_joint"]):
        raise ValueError("Wrong joint retention")
    return reason


def compare(rows, arm, policy, baseline):
    routes = Counter((state(r, arm, baseline), state(r, arm, policy)) for r in rows)
    states = ("analytic", "invalid", "dxf", "mesh", "both", "pass")

    def count(a, b):
        return sum(n for (x, y), n in routes.items() if x in a and y in b)

    passed = ("pass",)
    failed = states[:-1]
    out = {"before": count(passed, states), "after": count(states, passed)}
    out["kept"] = routes["pass", "pass"]
    out["gains"] = count(failed, passed)
    out["losses"] = count(passed, failed)
    out.update({"from_" + k: routes[k, "pass"] for k in failed})
    out.update({"to_" + k: routes["pass", k] for k in failed})
    out.update({"remaining_" + k: count(states, (k,)) for k in failed})
    if (
        out["before"] != out["kept"] + out["losses"]
        or out["after"] != out["kept"] + out["gains"]
    ):
        raise ValueError("Missing cases")
    return out


def run(root, published):
    private(root)
    p = root / "cumulative_grade"
    report = root / "cumulative_report"
    m, idx = inputs(p, "all", "grade_motion_limits")
    parent, _ = inputs(report, "all", "summarize_motion_limits")
    if parent["parent"] != digest(p / "all/done.json"):
        raise ValueError("Wrong grades")
    rows = [checked(p, idx, i) for i in range(1, 501)]
    with (report / "all/cumulative_scores.csv").open() as f:
        scores = {
            (r["support"], r["method"], r["schedule"]): r for r in csv.DictReader(f)
        }
    data = []
    for support in ("all", "outside", "prior", "novel"):
        group = [
            r
            for r in rows
            if {
                "all": True,
                "outside": not r["prior"],
                "prior": r["prior"],
                "novel": r["novel"],
            }[support]
        ]
        for arm in ARMS:
            for k in KINDS[1:]:
                for base in KINDS[: KINDS.index(k)]:
                    result = compare(group, arm, k, base)
                    for policy, label in ((k, "after"), (base, "before")):
                        if result[label] != int(
                            scores[support, arm, policy]["retained_joint"]
                        ):
                            raise ValueError("Changed count")
                    data.append(
                        dict(
                            support=support,
                            method=arm,
                            schedule=k,
                            baseline=base,
                            n=len(group),
                            **result,
                        )
                    )
    dest = root / "cumulative_routes"
    name = "cumroutes_changes.csv"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "parent": digest(report / "all/done.json"),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "grade_motion_limits",
                    "summarize_motion_limits",
                    "check_plan_evidence",
                )
            ),
        },
    }
    if published:
        prev, _ = inputs(dest, "all", Path(__file__).stem)
        if (
            prev != meta
            or not render(data)
            == (dest / "all" / name).read_bytes()
            == (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Report mismatch")
    else:
        dest.mkdir(exist_ok=True)
        record_json(dest / "protocol.json", meta)
        finish(dest, "all", {}, {name: data})
    print(name, digest(dest / "all" / name))
    print(digest(dest / "all/done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

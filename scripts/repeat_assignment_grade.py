"""Check all unfamiliar Combined predictions. Only complete initial matches can verify."""

import argparse
import json
from pathlib import Path

from assignment_ease import (
    METHODS,
    POLICIES,
    expand,
    expected,
    initial,
    reference,
    score,
    solve,
)
from predict_receiver import solve as previous
from repeat_assignment_draw import (
    PLAN,
    SEEDS,
    archive,
    checked,
    digest,
    private,
    read,
    signature,
)
from report_assignment_prior import load_rows, save
from score_coupled_images import cohort
from score_rule_recovery import score as recovery
from verify_occupancy import verify

from sewable.gen.stitch_program import compact

DRAW = "ec79d3b6eb40b909d6b6f17ae12d1eb180109a4484e90987bb3c26a43d9d4b0a"


def inspect(plan, ref):
    d = plan["drawing"]
    truth = reference(ref)
    z, tr, p = initial(d, *truth, None)
    data = {
        "valid": z["valid"],
        "complete": z["complete"],
        "iou_ppm": z["iou_ppm"],
        "f1_ppm": z["f1_ppm"],
        "full_rule": 0,
    }
    if p is not None:
        actual = recovery(
            expected(*truth),
            d["geometry"]["stitches"],
            expand(d["geometry"], plan["rules"]["original"]),
            tr["correspondence"],
        )["all"]
        data["full_rule"] = actual["full_rule"]
    if not z["complete"]:
        return {"initial": data}
    item = {**plan, "solutions": previous(d, plan["rules"])}
    solutions = solve(item)
    prior, _ = verify(item, ref)
    detail = score(item, prior, solutions, ref)
    if detail["scores"]["original"]["previous"]["full_rule"] != data["full_rule"]:
        raise ValueError("Match drift")
    return json.loads(
        compact(
            {
                "initial": data,
                "solutions": solutions,
                "previous": item["solutions"],
                **detail,
            }
        )
    )


def totals(rows):
    table = []
    for subset, n in (
        ("unseen", 111),
        ("other", 110),
        ("novel", 42),
        ("motivation", 1),
    ):
        group = [r for r in rows if subset == "unseen" or r[subset]]
        if len(group) != n:
            raise ValueError("Population")
        for s in SEEDS:
            v = [r["runs"][s] for r in group]
            header = {
                "subset": subset,
                "fit": s,
                "n": n,
                **{
                    k: sum(x["initial"][k] for x in v)
                    for k in ("valid", "complete", "full_rule", "iou_ppm", "f1_ppm")
                },
            }
            for k in POLICIES:
                for m in METHODS:
                    data = [x["scores"][k][m] for x in v if x["initial"]["complete"]]
                    before = [
                        x["scores"][k]["previous"]
                        for x in v
                        if x["initial"]["complete"]
                    ]
                    delta = [
                        a["joint"] - b["joint"]
                        for a, b in zip(data, before, strict=True)
                    ]
                    table.append(
                        {
                            **header,
                            "policy": k,
                            "solver": m,
                            **{
                                f: sum(x[f] for x in data)
                                for f in (
                                    "verified",
                                    "joint",
                                    "fallback",
                                    "self_pass",
                                    "stable_cut",
                                    "t2",
                                    "lost",
                                )
                            },
                            "joint_gain": delta.count(1),
                            "joint_loss": delta.count(-1),
                        }
                    )
    unique = []
    for subset in ("unseen", "other", "novel", "motivation"):
        group = [r for r in rows if subset == "unseen" or r[subset]]
        for k in POLICIES:
            for m in METHODS:
                counts = {
                    f: sum(
                        any(
                            v["initial"]["complete"] and v["scores"][k][m][f]
                            for v in r["runs"].values()
                        )
                        for r in group
                    )
                    for f in ("verified", "joint")
                }
                unique.append(
                    {
                        "subset": subset,
                        "n": len(group),
                        "policy": k,
                        "solver": m,
                        **counts,
                    }
                )
    return {"assignrepeat_scores.csv": table, "assignrepeat_unique.csv": unique}


def run(root, paired, refs, first, replay, published):
    private(root)
    src = root / "assignment_repeat"
    prior = read(src / "protocol.json")
    idx = read(src / "all.json")
    if not (
        digest(src / "all.json") == DRAW
        and prior["code"] == digest(Path("scripts/repeat_assignment_draw.py"))
        and prior["helpers"] == signature(prior["helpers"])
        and prior["plan"] == digest(PLAN)
        and idx["source"] == digest(src / "protocol.json")
        and prior["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Generation")
    old = {r["rank"]: r for r in load_rows(root) if r["unseen"]}
    if digest(refs) != read(root / "assignment_grade/protocol.json")["refs"]:
        raise ValueError("References")
    if list(old) != prior["schedule"] or len(old) != 111:
        raise ValueError("Different images")
    (name,) = [
        i for i, v in old.items() if v["results"][0]["scores"]["combined"]["feasible"]
    ]
    truth = cohort(paired, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "assignment_ease",
                "repeat_assignment_draw",
                "report_assignment_prior",
                "score_coupled_images",
                "score_stitch_vertex",
                "score_rule_recovery",
                "grade_neutral_joint",
                "verify_occupancy",
                "grade_forest_programs",
                "free_boundary_lengths",
                "predict_receiver",
                "guard_cut_geometry",
                "run_free_boundary",
            )
        ),
        "refs": digest(refs),
        "plan": digest(PLAN),
        "draw": DRAW,
        "initial": digest(root / "assignment_grade/all/done.json"),
    }
    out = root / "assignment_repeat_grade"

    def one(i):
        k = f"case_{i:03d}.json"
        d = checked(src, idx["files"], i)
        return {
            "input": idx["files"][k],
            "other": int(i != name),
            "motivation": int(i == name),
            "novel": old[i]["novel"],
            "runs": {s: inspect(d["runs"][s], truth[i - 1]) for s in SEEDS},
        }

    if not published:
        archive(out, stamp, list(old), one, first, replay)
    if first:
        return
    m = read(out / "all.json")
    if (
        stamp != read(out / "protocol.json")
        or digest(out / "protocol.json") != m["source"]
    ):
        raise ValueError("Different grade")
    rows = [checked(out, m["files"], i) for i in old]
    save(root / "assignment_grade/all", totals(rows), published)
    print(digest(out / "all.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

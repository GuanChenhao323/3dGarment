"""Evaluate frozen panel-size alternatives and reuse identical Combined outputs."""

import argparse
from pathlib import Path

from check_repeat_limits import SCORES
from plan_panel_scales import (
    ARMS,
    DRAW,
    PLAN,
    SEEDS,
    archive,
    checked,
    digest,
    private,
    read,
    signature,
)
from repeat_assignment_grade import POLICIES, cohort, inspect, save

SIZES = "459d72aafd5caebccb01cb27c8c7427e17a72e846894f30f47896de89b154c56"
ALL = ("unchanged", *ARMS)


def results(plan, v, old, ref):
    out = {}
    for arm in ALL:
        candidate = v.get(arm, {})
        accepted = candidate.get("status") == "ok"
        res = old
        if accepted:
            d = {**plan["drawing"], "geometry": candidate["geometry"]}
            res = inspect({**plan, "drawing": d}, ref)
        r = candidate["radius"] if accepted else v.get("radius")
        detail = {
            "candidate": int(v["gate"] == "candidate"),
            "accepted": int(accepted),
            "rejected": int(bool(candidate) and not accepted),
            "size_um": round(1000 * candidate["peak"]) if accepted else 0,
            "reachable": int(r is not None and r <= 10),
            **res["initial"],
        }
        for pol in POLICIES:
            value = res["scores"][pol]["reserve"] if res["initial"]["complete"] else {}
            detail[pol] = {
                k: value.get(k, 0)
                for k in (
                    "joint",
                    "verified",
                    "full_rule",
                    "t2",
                    "self_pass",
                    "stable_cut",
                    "lost",
                    "fixed",
                    "harmed",
                    "iou_ppm",
                    "f1_ppm",
                    "peak_um",
                    "fallback",
                )
            }
        detail["correct_reachable"] = (
            detail["reachable"] * detail["complete"] * detail["full_rule"]
        )
        out[arm] = {"summary": detail}
        if accepted:
            out[arm]["grade"] = res
    return out


def flat(x, arm, pol):
    v = x[arm]["summary"]
    return {
        **{k: c for k, c in v.items() if k not in POLICIES},
        **{"post_" + k: c for k, c in v[pol].items()},
    }


def aggregate(rows):
    counts, unique = [], []
    for group, n in (("unseen", 111), ("other", 110), ("novel", 42), ("motivation", 1)):
        pool = [r["runs"] for r in rows if group == "unseen" or r[group]]
        if len(pool) != n:
            raise ValueError("Subset drift")
        for arm in ALL:
            for pol in POLICIES:
                head = {"group": group, "n": n, "arm": arm, "policy": pol}

                def hits(row, a, pol=pol):
                    return int(any(flat(row[s], a, pol)["post_joint"] for s in SEEDS))

                unique.append(
                    {
                        **head,
                        "joint": sum(hits(x, arm) for x in pool),
                        "exclusive": sum(
                            hits(x, arm)
                            and not any(hits(x, b) for b in ALL if b != arm)
                            for x in pool
                        ),
                        "lost": sum(
                            hits(x, "unchanged") and not hits(x, arm) for x in pool
                        ),
                    }
                )
                for s in SEEDS:
                    vals = [flat(x[s], arm, pol) for x in pool]
                    prior = [flat(x[s], "unchanged", pol) for x in pool]
                    out = {k: sum(x[k] for x in vals) for k in vals[0]}
                    for k in ("post_peak_um", "size_um"):
                        out["max_" + k] = max(x[k] for x in vals)
                    for k in (
                        "complete",
                        "full_rule",
                        "post_verified",
                        "post_joint",
                        "correct_reachable",
                    ):
                        diff = [v[k] - w[k] for v, w in zip(vals, prior, strict=True)]
                        out[k + "_gain"] = diff.count(1)
                        out[k + "_loss"] = diff.count(-1)
                    counts.append({**head, "fit": s, **out})
    return {"pdsize_counts.csv": counts, "pdsize_unique.csv": unique}


def run(root, paired, refs, first, replay, published):
    private(root)
    src = root / "assignment_repeat"
    grade = root / "assignment_repeat_grade"
    size = root / "panel_scales"
    out = root / "panel_scales_grade"
    inputs = []
    for folder, sha in ((src, DRAW), (grade, SCORES), (size, SIZES)):
        idx = read(folder / "all.json")
        if (
            digest(folder / "all.json") != sha
            or digest(folder / "protocol.json") != idx["source"]
        ):
            raise ValueError("Source")
        inputs.append((folder, idx["files"]))
    prior = read(grade / "protocol.json")
    m = read(size / "protocol.json")
    d = read(src / "protocol.json")
    if not (
        d["paired"] == digest(paired / "paired.json")
        and prior["refs"] == digest(refs)
        and prior["code"] == digest(Path("scripts/repeat_assignment_grade.py"))
        and m["code"] == digest(Path("scripts/plan_panel_scales.py"))
        and m["plan"] == digest(PLAN)
        and m["draw"] == prior["draw"] == DRAW
        and all(signature(v["helpers"]) == v["helpers"] for v in (prior, m))
    ):
        raise ValueError("Grade source")
    stamp = {
        "code": digest(Path(__file__)),
        "draw": DRAW,
        "baseline": SCORES,
        "size": SIZES,
        "refs": prior["refs"],
        "plan": digest(PLAN),
    }
    truth = cohort(paired, refs)

    def one(i):
        p, g, q = [checked(folder, idx, i) for folder, idx in inputs]
        if g["input"] != q["input"] or g["input"] != inputs[0][1][f"case_{i:03d}.json"]:
            raise ValueError("Mismatch")
        return {
            **{k: g[k] for k in ("novel", "motivation", "other")},
            "runs": {
                s: results(p["runs"][s], q["runs"][s], g["runs"][s], truth[i - 1])
                for s in SEEDS
            },
        }

    schedule = d["schedule"]
    if not published:
        archive(out, stamp, schedule, one, first, replay)
    if first:
        return
    idx = read(out / "all.json")
    if stamp != read(out / "protocol.json") or idx["source"] != digest(
        out / "protocol.json"
    ):
        raise ValueError("Grading changed")
    rows = [checked(out, idx["files"], i) for i in schedule]
    save(root / "assignment_grade/all", aggregate(rows), published)
    print(digest(out / "all.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

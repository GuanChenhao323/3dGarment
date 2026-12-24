"""Independent signed matching after blind selection and projection."""

import argparse
import json
from pathlib import Path

import numpy as np
from score_stitch_program import reference
from summarize_visual_mates import interval

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_graph_vote as src
from experiments.structure import draw_novel_counts as model
from experiments.structure import gather_opportunity as audit
from experiments.structure import grade_chord_frame as grade

SPEC = src.SPEC
STUDY = "grade_graph_vote"
PARENTS = {
    audit.STUDY: "e875419ce7f4d97abf615b60160b2ca04a68590fb8542d3a67ed4b4a05ccb713",
    audit.base.STUDY: audit.ARCHIVES[audit.base.STUDY],
    "draw": src.ARCHIVES["draw"],
}
BINARY = (
    "incidence",
    "oriented",
    "exact",
    "complete",
    "signed",
    "valid",
    "relation_rejected",
    "solver_failed",
    "signed_verified",
    "signed_joint",
    "t1_fail",
    "t2",
)
FIELDS = (*BINARY, "iou_ppm", "f1_ppm")
METHODS = ("equal", "late")
STAGES = ("generation", "order", "matching", "orientation", "verification", "verified")


def stage(z):
    if z["drawing_failed"]:
        return "generation"
    if not z["oriented"]:
        return "order"
    if not z["complete"]:
        return "matching"
    if not z["signed"]:
        return "orientation"
    return "verified" if z["signed_verified"] else "verification"


def initial(d, gt, z):
    if not z["complete"]:
        return 0
    a = model.match.assignments(src.neutral.geometry(d), gt[0])["original"]
    if not a["complete"]:
        raise ValueError("Changed correspondence")
    return a["signed"]


def evaluate(items, sig, ref):
    run, prior, study, draw = items
    if (
        prior["input"][1:3] != sig[2:]
        or study["input"][1] != sig[3]
        or run["input"][4] != sig[3]
        or run["input"][5] != study["input"][2]
        or run["owners"] != src.shared(run["actions"])
    ):
        raise ValueError("Wrong parents")
    gt = reference(ref)
    target = old.structure(json.loads(ref["geometry_text"]))
    scores = {}
    proofs = {}
    for arm, t in run["actions"].items():
        if run["owners"][arm] != arm:
            continue
        top = old.compare(old.shape(t), target)
        signed = None
        if arm == "joint":
            d = draw["drawings"][draw["owners"]["joint"]]["free"]["drawing"]
        else:
            z = run["entries"][arm]
            d = z["drawing"]
        for method in METHODS:
            tag = arm + "_" + method
            if arm == "joint":
                s = study["scores"]["late" if method == "late" else "equal10"]
                if (
                    s["signed_verified"] != prior[method]
                    or s["complete"] != prior["complete"]
                ):
                    raise ValueError("Wrong control")
            else:
                key = "separate" if method == "late" else "equal"
                entry = {
                    "drawing": d,
                    "solution": z["solutions"][key],
                    "rules": z["rules"][key],
                }
                decl = z["decl"] if method == "late" else entry["rules"]
                s, proofs[tag] = grade.assess(entry, decl, top, ref, target, gt)
            if signed is None:
                signed = initial(d, gt, s)
            if s["signed_verified"] > signed or signed > top["oriented"]:
                raise ValueError("Inconsistent signed map")
            scores[tag] = {
                **{k: top[k] for k in ("incidence", "oriented", "exact")},
                **s,
                "signed": signed,
                "drawing_failed": int(d["status"] != "ok"),
            }
        if scores[arm + "_late"]["complete"] != scores[arm + "_equal"]["complete"]:
            raise ValueError("Changed initial assignment")
    if prior["required"] and prior["signed"] != scores["joint_late"]["signed"]:
        raise ValueError("Wrong baseline")
    for arm, owner in run["owners"].items():
        for method in METHODS:
            scores[arm + "_" + method] = scores[owner + "_" + method]
    return {
        **{k: prior[k] for k in ("contour", "required", "unseen", "novel")},
        "proof": proofs,
        "scores": scores,
    }


def decision(all_rows, required, arm):
    vote = all_rows["vote"]
    ref = all_rows[arm]
    return int(
        all(required["vote"][k] > required[arm][k] for k in ("signed", "reached"))
        and all(vote[k] > ref[k] for k in ("signed_verified", "signed_joint"))
        and vote["t1_fail"] <= ref["t1_fail"]
        and all(vote[k] >= ref[k] - 500000 for k in ("iou_ppm", "f1_ppm"))
    )


def contrast(group, sub, a, b):
    d = np.array(
        [[r["scores"][a][k] - r["scores"][b][k] for k in FIELDS] for r in sub], float
    )
    d[:, len(BINARY) :] /= 1e6
    return [
        {
            "group": group,
            "a": a,
            "b": b,
            "metric": k,
            "higher": int((d[:, j] > 0).sum()),
            "lower": int((d[:, j] < 0).sum()),
            "diff_ppm": m,
            "lo": lo,
            "hi": hi,
        }
        for j, (k, (m, lo, hi)) in enumerate(zip(FIELDS, interval(d), strict=True))
    ]


def tables(rows):
    totals = []
    pairs = []
    stages = []
    groups = {}
    for group, n in (("all", 500), ("required", 338), ("unseen", 111), ("novel", 42)):
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Missing cases")
        groups[group] = {}
        for arm in src.ARMS:
            a, b = arm + "_late", arm + "_equal"

            def delta(r, x=a, y=b):
                return (
                    r["scores"][x]["signed_verified"]
                    - r["scores"][y]["signed_verified"]
                )

            for method in METHODS:
                key = arm + "_" + method
                data = [r["scores"][key] for r in sub]
                z = {f: sum(r[f] for r in data) for f in (*FIELDS, "drawing_failed")}
                z["reached"] = len(
                    {r["contour"] for r in sub if r["scores"][key]["signed"]}
                )
                totals.append(
                    {
                        "group": group,
                        "arm": arm,
                        "method": method,
                        "n": n,
                        **z,
                        "gain": sum(delta(r) > 0 for r in sub),
                        "loss": sum(delta(r) < 0 for r in sub),
                        "gain_structures": len(
                            {r["contour"] for r in sub if delta(r) > 0}
                        ),
                        "loss_structures": len(
                            {r["contour"] for r in sub if delta(r) < 0}
                        ),
                    }
                )
                if method == "late":
                    groups[group][arm] = z
            pairs.extend(contrast(group, sub, a, b))
        for arm in ("first", "joint"):
            pairs.extend(contrast(group, sub, "vote_late", arm + "_late"))
        for a, b in (("vote", "first"), ("first", "vote")):
            added = [
                r["scores"][a + "_late"]
                for r in sub
                if r["scores"][a + "_late"]["incidence"]
                and not r["scores"][b + "_late"]["incidence"]
            ]
            stages.append(
                {
                    "group": group,
                    "winner": a,
                    "n": len(added),
                    **{k: sum(stage(r) == k for r in added) for k in STAGES},
                }
            )
    if [groups["all"][k]["incidence"] for k in src.ARMS] != [316, 308, 330]:
        raise ValueError("Changed graph records")
    gate = [
        {"baseline": arm, "pass": decision(groups["all"], groups["required"], arm)}
        for arm in ("first", "joint")
    ]
    return {
        "graph_vote_scores.csv": totals,
        "graph_vote_pairs.csv": pairs,
        "graph_vote_gate.csv": gate,
        "graph_vote_transfer.csv": stages,
    }


def run(root, paired, refs, published):
    old.private(root)
    path = root / src.STUDY
    tag = old.read(path / "protocol.json")
    orig = old.read(root / audit.STUDY / "protocol.json")
    if (
        tag["code"] != old.digest(Path(src.__file__))
        or tag["spec"] != old.digest(SPEC)
        or tag["archives"] != src.ARCHIVES
        or tag["paired"] != old.digest(paired / "paired.json")
        or orig["paired"] != tag["paired"]
        or orig["refs"] != old.digest(refs)
    ):
        raise ValueError("Inputs drift")
    archives = {src.STUDY: old.digest(path / "all/done.json"), **PARENTS}
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    if sorted(arc[0][1]) != [f"case_{i:03d}.json" for i in range(1, 501)]:
        raise ValueError("Incomplete drawings")
    cohort = old.cohort(paired, refs)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": archives,
        "paired": tag["paired"],
        "refs": orig["refs"],
        "draw": tag["code"],
        "grade": old.digest(Path(grade.__file__)),
        "base": old.digest(Path(model.__file__)),
        "matcher": old.digest(Path(model.match.__file__)),
        "helpers": model.signature(
            (
                "score_stitch_program",
                "score_rule_recovery",
                "audit_joint_ease",
                "grade_redraw",
                "summarize_visual_mates",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            z = evaluate(items, sig, cohort[i - 1])
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))

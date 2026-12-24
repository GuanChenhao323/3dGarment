"""Decompose gather opportunities on the original neutral drafts. Diagnostics only."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from guard_cut_geometry import failures
from predict_receiver import solve
from score_rule_recovery import expected, score
from score_stitch_program import reference
from solve_local_seam_graph import residual
from stitch_topology import contour_key

from experiments.structure import audit_novel_counts as old
from experiments.structure import blind_radius as src
from experiments.structure import draw_novel_counts as model
from experiments.structure import grade_blind_radius as base
from experiments.structure import route_clusters as clusters
from sewable.gen.stitch_program import compact, expand, pack

SPEC = Path("docs/gather-opportunity.md")
STUDY = "gather_opportunity"
ARCHIVES = {
    clusters.STUDY: "be85faefdaec71c9553f5550fc0c798ca76458972b365dcdb7915c2f0be3277c",
    base.STUDY: "7c56e10f23244259e43d039e6ed9447cdc937ba3557c29544c2abe20c57f82c9",
    **{k: base.PARENTS[k] for k in ("draw", "neutral_joint", "neutral_grade")},
}
CATEGORIES = ("site", "side", "amount", "within")
DEFECTS = ("solver", "cut", "length", "other")
match = model.match


def mismatch(target, predicted):
    hits = target["gather"]
    if hits["kind"] != hits["target"] or hits["kind"] != predicted:
        return "site"
    if hits["side"] != predicted:
        return "side"
    return "amount" if hits["three"] != predicted else "within"


def outcome(sol, p, a, obj, codes, gt, ops):
    if sol["status"] != "ok":
        return {"pass": 0, "verified": 0, "defect": "solver", "over": []}
    q = src.solver.restore(p, **sol["step"])
    if src.motion.peak(p, q) > 10.00001:
        raise ValueError("Invalid shift")
    bad = [j for j, op in enumerate(ops) if residual(q, op) > 3]
    cut = bool(failures(q))
    if cut or bad:
        return {
            "pass": 0,
            "verified": 0,
            "defect": "cut" if cut else "length",
            "over": bad,
        }
    b = match.assignments(q, gt[0])["original"]
    grade = match.grade(p, q, obj, codes, *gt, a, b)
    ok = grade["signed_verified"]
    return {
        "pass": ok,
        "verified": grade["verified"],
        "defect": "none" if ok else "other",
        "over": [],
    }


def evaluate(items, sig, ref, pilot):
    prior, study, draw, n, ctrl = items
    if (
        prior["input"][0] != sig[1]
        or study["input"][1:3] != sig[2:4]
        or study["input"][4] != sig[4]
        or ctrl["input"]["draw"] != sig[2]
        or ctrl["input"]["neutral_joint"] != sig[3]
    ):
        raise ValueError("Wrong parents")
    d = draw["drawings"][draw["owners"]["joint"]]["free"]["drawing"]
    obj = d["geometry"]
    rules = n["rules"]["separate"]
    current = n["solutions"]["separate"]
    if pilot and solve(d, {"separate": rules})["separate"] != current:
        raise ValueError("Predicted pilot solve changed")
    graph = old.structure(json.loads(ref["geometry_text"]))
    key = hashlib.sha256(compact(contour_key(*graph)).encode()).hexdigest()
    if key != prior["contour"]:
        raise ValueError("Wrong contour")
    gt = reference(ref)
    truth = expected(*gt)
    tr = ctrl["proof"]["initial"]
    pred = expand(obj, rules)
    if any(t[0] not in ("seam_equal", "gather") for t in pred):
        raise ValueError("Expected gather-only policy")
    stats = score(truth, obj["stitches"], pred, tr["correspondence"])
    count = stats["gather"]["target"]
    late, equal = [study["scores"][k] for k in ("late", "equal10")]
    if not late["complete"] == equal["complete"] == stats["all"]["complete"]:
        raise ValueError("Complete match drift")
    gain = late["signed_verified"] - equal["signed_verified"]
    z = {
        "contour": key,
        "unseen": study["unseen"],
        "novel": study["novel"],
        "required": int(count > 0),
        "complete": late["complete"],
        "equal": equal["signed_verified"],
        "late": late["signed_verified"],
        "gain": int(gain > 0),
        "loss": int(gain < 0),
        "signed": 0,
        "eligible": 0,
        "sites": count,
        "predicted": sum(t[0] == "gather" for t in pred),
    }
    if not count or not late["complete"]:
        return z
    p = src.geometry(d)
    a = match.assignments(p, gt[0])["original"]
    if not a["complete"]:
        raise ValueError("Incomplete initial assignment")
    z["signed"] = a["signed"]
    if not a["signed"]:
        if z["late"] or z["equal"]:
            raise ValueError("Unsigned verification")
        return z
    if z["equal"]:
        return z
    z["eligible"] = 1
    ops = tr["ops"]
    if compact(match.transfer(p, *gt, a)[2]) != compact(ops):
        raise ValueError("Transferred declarations changed")
    codes = pack(obj, ops)
    oracle = [v if v and v[0] == "gather" else 0 for v in codes]
    if sum(bool(v) for v in oracle) != count:
        raise ValueError("Lost gather operation")
    z["mismatch"] = mismatch(stats, z["predicted"])
    q = src.solver.restore(p, **n["solutions"]["equal"]["step"])
    err = [op[0] for op in ops if residual(q, op) > 3]
    if len(err) != equal["over"]:
        raise ValueError("Wrong equality diagnostic")
    z["gather_error"] = int("gather" in err)
    z["gather_only"] = int(set(err) == {"gather"})
    test = solve(d, {"gather": oracle})["gather"]
    proof = {
        "late": outcome(current, p, a, obj, rules, gt, ops),
        "gather": outcome(test, p, a, obj, oracle, gt, ops),
        "declared": outcome(
            ctrl["proof"]["privileged"]["solution"], p, a, obj, codes, gt, ops
        ),
    }
    if (
        proof["late"]["pass"] != z["late"]
        or proof["declared"]["verified"] != ctrl["scores"]["declared"]["verified"]
    ):
        raise ValueError("Replayed verification changed")
    z.update(
        gather=proof["gather"]["pass"],
        declared=proof["declared"]["pass"],
        proof=proof,
        diagnostic=test,
    )
    return z


def classify(r):
    out = ["all"]
    if r["gain"]:
        out.append("gain")
    if r["loss"]:
        out.append("loss")
    if not r["required"]:
        out.append("no_gather")
        return out
    out.append("required")
    if not r["complete"]:
        out.append("incomplete")
        return out
    out.append("complete")
    if not r["signed"]:
        out.append("unsigned")
        return out
    out.append("signed")
    if r["equal"]:
        out.append("equal_pass")
        return out
    out.append("opportunity")
    if r["late"]:
        out.append("captured")
        if r["gather_error"]:
            out.append("gain_gather_error")
        if r["gather_only"]:
            out.append("gain_only_gather_error")
    else:
        out.append("miss")
        if r["gather"]:
            out.extend(["rescued", "miss_" + r["mismatch"]])
    if r["gather"]:
        out.append("gather_ref")
        if not r["declared"]:
            out.append("ease_loss")
    else:
        if r["late"]:
            out.append("ref_loss")
        if r["declared"]:
            out.append("ease_gain")
        out.append("fail_" + r["proof"]["gather"]["defect"])
    if r["declared"]:
        out.append("declared")
    return out


def tables(rows):
    net = Counter()
    for r in rows:
        net[r["contour"]] += r["gain"] - r["loss"]
    if len(net) != 325 or max(net.values()) != 11 or sum(net.values()) != 21:
        raise ValueError("Cohort drift")
    peak = {k for k, v in net.items() if v == 11}
    fields = (
        "all",
        "required",
        "no_gather",
        "complete",
        "incomplete",
        "unsigned",
        "signed",
        "equal_pass",
        "opportunity",
        "gain",
        "loss",
        "captured",
        "gain_gather_error",
        "gain_only_gather_error",
        "miss",
        "gather_ref",
        "rescued",
        "ref_loss",
        "declared",
        "ease_gain",
        "ease_loss",
        *("miss_" + k for k in CATEGORIES),
        *("fail_" + k for k in DEFECTS),
    )
    report = []
    cross = []
    for group in ("all", "peak", "rest", "unseen", "novel"):
        selected = [
            r
            for r in rows
            if group == "all"
            or (group == "peak" and r["contour"] in peak)
            or (group == "rest" and r["contour"] not in peak)
            or r.get(group, 0) == 1
        ]
        if (
            group in ("all", "unseen", "novel")
            and len(selected) != {"all": 500, "unseen": 111, "novel": 42}[group]
        ):
            raise ValueError("Changed sample count")
        for f in fields:
            found = [r for r in selected if f in classify(r)]
            report.append(
                {
                    "group": group,
                    "stage": f,
                    "designs": len(found),
                    "structures": len({r["contour"] for r in found}),
                }
            )
        for i in range(8):
            bits = [(i >> j) & 1 for j in (2, 1, 0)]
            found = [
                r
                for r in selected
                if r["eligible"] and [r["late"], r["gather"], r["declared"]] == bits
            ]
            cross.append(
                {
                    "group": group,
                    "late": bits[0],
                    "gather_ref": bits[1],
                    "declared": bits[2],
                    "designs": len(found),
                    "structures": len({r["contour"] for r in found}),
                }
            )
    totals = {z["stage"]: z["structures"] for z in report if z["group"] == "all"}
    decision = {
        "upstream": int(2 * totals["signed"] < totals["required"]),
        "prediction": int(2 * totals["rescued"] > totals["miss"]),
    }
    return {
        "gather_opportunity.csv": report,
        "gather_opportunity_cross.csv": cross,
        "gather_opportunity_gate.csv": [decision],
    }


def run(root, paired, refs, published, full):
    old.private(root)
    cohort = old.cohort(paired, refs)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "paired": old.digest(paired / "paired.json"),
        "refs": old.digest(refs),
        "match": old.digest(Path(match.__file__)),
        "assign": old.digest(Path(match.alg.__file__)),
        "helpers": model.signature(
            (
                "guard_cut_geometry",
                "score_rule_recovery",
                "free_boundary_lengths",
                "predict_receiver",
                "stitch_topology",
                "score_stitch_program",
            )
        ),
    }
    orig = old.read(root / base.STUDY / "protocol.json")
    if stamp["paired"] != orig["paired"] or stamp["refs"] != orig["refs"]:
        raise ValueError("Changed reference cohort")
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(d, f, i) for d, f in arc]
            z = evaluate(items, sig, cohort[i - 1], i <= 8)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)
        if not published and not full:
            break


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    cli.add_argument("--full", action="store_true")
    run(**vars(cli.parse_args()))

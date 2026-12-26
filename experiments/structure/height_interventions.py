"""Privileged repair of disjoint operation and numerical error sites on sealed drawings."""

import argparse
import json
from pathlib import Path

from compare_visible_repairs import pair
from free_boundary_lengths import restore
from free_pair_readout import project
from predict_stitch_program import digest, read
from score_rule_recovery import agreement
from seam_fragments import signature

from experiments.structure import grade_supervision as sup
from sewable.gen.stitch_program import compact, expand

SPEC = Path("docs/height-interventions.md")
prior = sup.prior
audit = prior.audit
draw = sup.draw
ARMS = {"height": (draw.prior, prior, "predicted"), "direct": (draw, sup, "mode")}
FIELDS = tuple(dict.fromkeys((*audit.FIELDS, *audit.EXTRA)))
FIXES = ("role", "amount", "both", "exact")
POLICIES = ("raw", "original", "attach", *FIXES)
SUPPORT = {"all": 500, "unseen": 111, "novel": 42}


def split(stitches, ops, truth, trace):
    """Classify using reference lengths. Never use predicted lengths for the mask."""
    ref = {pair(*s[1:3]): s for s in trace["oracle"]}
    issued = {pair(*s[1:3]): s for s in ops}
    if (
        not (len(ref) == len(ops) == len(issued) == len(stitches) == len(truth))
        or ref.keys() != issued.keys()
    ):
        raise ValueError("Requires complete assignment")
    labels = {}
    seen = set()
    for st, link in zip(stitches, trace["correspondence"], strict=True):
        key = pair(*st[:2])
        if link["source"] != "gt_match" or key in labels:
            raise ValueError("Not one-to-one")
        ga, gb = link["gt"]
        target = pair(ga, gb)
        if target in seen:
            raise ValueError("Repeated target")
        seen.add(target)
        kind, donor, value, length = truth[target]
        direction = tuple(st[0] if tuple(ga) == donor else st[1])
        cmd = ref[key]
        if (
            kind != cmd[0]
            or kind != "seam_equal"
            and (tuple(cmd[1]) != direction or cmd[3] != value)
        ):
            raise ValueError("Inconsistent transferred request")
        hits = agreement(kind, value, length, issued[key], direction)
        labels[key] = (
            "keep" if hits.get("three") else "amount" if hits.get("side") else "role"
        )
    order = sorted(labels)
    site = [labels[k] for k in order]
    requests = {
        policy: [
            ref[k]
            if policy == "exact"
            or labels[k] == policy
            or (policy == "both" and labels[k] != "keep")
            else issued[k]
            for k in order
        ]
        for policy in FIXES
    }
    return site, requests


def subset(row):
    return {k: row[k] for k in FIELDS}


def simulate(entry, arm, method, ref, scores):
    raw = scores["raw"]
    baseline = scores["original"]
    d = entry["drawing"]
    obj = d["geometry"]
    gt = audit.reference(ref)
    truth = audit.expected(*gt)
    base, tr, p = audit.initial(d, *gt, None)
    if base["complete"] != 1 or any(
        base[k] != raw[k] for k in ("matched", "over", "iou_ppm", "f1_ppm")
    ):
        raise ValueError("Unreproducible match")
    trace = audit.as_trace(tr)
    ctx = audit.mapping_of(p, ref, trace)
    issues = audit.failures(p)
    exact = prior.levels(
        audit.structure(obj), audit.structure(json.loads(ref["geometry_text"]))
    )["exact"]
    stitches = obj["stitches"]
    key = arm + "_" + method
    ops = expand(obj, entry["rules"][key])
    original = entry["solutions"][key]
    sites, commands = split(stitches, ops, truth, trace)
    if baseline["full_rule"] != int(all(s == "keep" for s in sites)):
        raise ValueError("Rule check disagrees with masks")
    z = {k: baseline[k] for k in (*audit.FIELDS, "peak_um")}
    q = restore(p, **original["step"]) if original["status"] == "ok" else None

    def grade(x, v, rules):
        return audit.program(x, v, rules, truth, stitches, trace, exact)

    if grade(q, z, ops) != baseline:
        raise ValueError("Original grade drift")
    scores["attach"] = grade(q, z, commands["exact"])
    if scores["attach"]["joint"] != baseline["verified"]:
        raise ValueError("Unexpected attachment outcome")
    proof = {
        "initial": tr,
        "original": ops,
        "sites": sites,
        "commands": commands,
        "solutions": {},
        "checks": {},
    }
    known = {}
    cache = {}
    for name, sol in entry["solutions"].items():
        issued = expand(obj, entry["rules"][name])
        code = compact(sorted(issued, key=lambda t: pair(*t[1:3])))
        known[code] = sol
    # Sharing is local to this exact starting drawing and instruction list.
    cache[compact(original)] = (z, q, "original")
    for policy, requests in commands.items():
        code = compact(requests)
        if code not in known:
            known[code] = project({"repair": requests}, p)["repair"]
        sol = known[code]
        proof["solutions"][policy] = sol
        key = compact(sol)
        if key not in cache:
            z, q, detail = audit.geometry(p, ctx, trace, base, issues, sol, exact)
            proof["checks"][policy] = detail
            cache[key] = (z, q, policy)
        else:
            z, q, owner = cache[key]
            proof["checks"][policy] = {"reuse": owner}
        s = scores[policy] = grade(q, z, requests)
        expected = int(
            (policy in ("both", "exact"))
            or ("amount" if policy == "role" else "role") not in sites
        )
        if s["full_rule"] != expected or s["peak_um"] > 10000:
            raise ValueError("Bad intervention")
    return proof


def evaluate(arm, ref, items, sig):
    source, _, method = ARMS[arm]
    archive, grade = items
    if grade["input"][source.STUDY] != sig[source.STUDY]:
        raise ValueError("Different inputs")
    history = grade["scores"][arm]
    scores = {"raw": subset(history["raw"]), "original": subset(history[method])}
    if not scores["raw"]["complete"]:
        if scores["original"]["joint"] or scores["original"]["verified"]:
            raise ValueError("Verified incomplete drawing")
        scores.update({m: scores["original"] for m in ("attach", *FIXES)})
        proof = None
        label = "incomplete"
    else:
        draft = archive["entries"][archive["owners"][arm]]
        proof = simulate(draft, arm, method, ref, scores)
        sites = set(proof["sites"]) - {"keep"}
        label = "mixed" if len(sites) == 2 else next(iter(sites), "correct")
    return {
        **{k: grade[k] for k in ("group", "unseen", "novel")},
        "category": label,
        "scores": scores,
        "proof": proof,
    }


CONTRASTS = tuple((k, "original") for k in ("attach", *FIXES)) + (
    ("exact", "attach"),
    ("exact", "both"),
    ("role", "amount"),
)


def decision(total, effects):
    a, b = total["exact"], total["raw"]
    fidelity = all(a[k] >= b[k] - 2000 * b["n"] for k in ("iou_sum", "f1_sum"))
    cut = a["t1_fail"] <= b["t1_fail"]
    better = effects["exact_original"]["lo"] > 0
    gap = effects["role_amount"]
    role = gap["lo"] > 0 and effects["role_original"]["lo"] > 0
    amount = gap["hi"] < 0 and effects["amount_original"]["lo"] > 0
    if not fidelity or not cut:
        focus = "protection"
    elif not better:
        focus = "coverage"
    elif role:
        focus = "role"
    elif amount:
        focus = "amount"
    else:
        focus = "mixed"
    return {
        "fidelity": int(fidelity),
        "cut": int(cut),
        "benefit": int(better),
        "role": int(role),
        "amount": int(amount),
        "focus": focus,
    }


def tables(arm, rows):
    summary = []
    cases = []
    paired = []
    gates = []
    for group, n in SUPPORT.items():
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Incorrect population")
        total = {}
        for policy in POLICIES:
            a = [r["scores"][policy] for r in seq]
            sums = {k: sum(v[k] for v in a) for k in FIELDS}
            if (
                sums["valid"]
                + sum(
                    sums[k]
                    for k in (
                        "generation_rejected",
                        "solver_failed",
                        "relation_rejected",
                    )
                )
                != n
            ):
                raise ValueError("Failure count")
            sums.update(
                peak_um=max(v["peak_um"] for v in a),
                iou_sum=sums["iou_ppm"],
                f1_sum=sums["f1_ppm"],
                still=sum(v["valid"] and v["peak_um"] == 0 for v in a),
                no_match=sum(v["valid"] and v["matched"] == 0 for v in a),
            )
            for k in ("iou_ppm", "f1_ppm", "cd_um"):
                sums[k] = round(sums[k] / n)
            total[policy] = {"group": group, "policy": policy, "n": n, **sums}
            summary.append(total[policy])
        for label in ("incomplete", "correct", "role", "amount", "mixed"):
            block = [r for r in seq if r["category"] == label]
            cases.append(
                {
                    "group": group,
                    "category": label,
                    "n": len(block),
                    **{
                        k + "_sites": sum(
                            r["proof"]["sites"].count(k) for r in block if r["proof"]
                        )
                        for k in ("role", "amount")
                    },
                    **{
                        m: sum(r["scores"][m]["joint"] for r in block)
                        for m in POLICIES
                        if m != "raw"
                    },
                }
            )
        keys = [a + "_" + b for a, b in CONTRASTS] + ["interaction"]
        delta = []
        for r in seq:
            v = {m: r["scores"][m]["joint"] for m in POLICIES}
            delta.append(
                [v[a] - v[b] for a, b in CONTRASTS]
                + [v["both"] - v["role"] - v["amount"] + v["original"]]
            )
        effects = {r["metric"]: r for r in sup.paired(seq, keys, delta)}
        for j, k in enumerate(keys):
            paired.append(
                {"group": group, "n": n, **effects[k], "net": sum(v[j] for v in delta)}
            )
        if group == "all":
            gates.append(decision(total, effects))
    return {
        arm + "_intervention_" + k + ".csv": r
        for k, r in (
            ("scores", summary),
            ("cases", cases),
            ("pairs", paired),
            ("gate", gates),
        )
    }


def run(root, paired, refs, arm, archive, grade, full, published):
    source, prior_grade, _ = ARMS[arm]
    protocol = read(root / prior_grade.STUDY / "protocol.json")
    if (
        protocol["archives"][source.STUDY] != archive
        or protocol["code"] != digest(Path(prior_grade.__file__))
        or protocol["paired"] != digest(paired / "paired.json")
        or protocol["refs"] != digest(refs)
        or read(root / source.STUDY / "protocol.json")["code"]
        != digest(Path(source.__file__))
    ):
        raise ValueError("Wrong archive or code")
    study = arm + "_interventions"
    tag = {
        "arm": arm,
        "archives": {source.STUDY: archive, prior_grade.STUDY: grade},
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "refs": protocol["refs"],
        "paired": protocol["paired"],
        "modules": [
            digest(Path(m.__file__))
            for m in (draw, sup, prior, draw.prior, draw.old, audit)
        ],
        "helpers": signature(
            (
                "score_stitch_vertex",
                "score_stitch_program",
                "score_rule_recovery",
                "grade_port_stream",
                "free_boundary_lengths",
                "free_pair_readout",
                "shared_lengths",
                "cluster_plan_rules",
                "run_free_boundary",
                "rematch_coupled_images",
                "solve_local_seam_graph",
                "guard_cut_geometry",
                "audit_sewn_order",
            )
        ),
    }
    if full:
        draw.old.base.check(root / study, "first")
    cohort = draw.old.cohort(paired, refs)
    draw.stage(
        root,
        study,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(arm, cohort[i - 1], items, sig),
        lambda rows: tables(arm, rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("archive")
    p.add_argument("grade")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

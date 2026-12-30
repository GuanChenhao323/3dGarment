"""Independent assignment and fixed-address checks of the S368 geometry experiment."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import early_gather_draw as draw
from sewable.gen.stitch_program import expand

cross = draw.cross
old = cross.past.prior
audit = cross.audit
store = cross.store
STUDY = "grade_early_gather"
HISTORY = "984ee0a1bdeb94b2f7003c74b3bd7510a6ee65acdf8db500a59519ad7a617caf"
ARCHIVES = {
    **draw.ARCHIVES,
    old.STUDY: cross.past.SCORES,
    cross.screen.prev.history.old.STUDY: cross.ARCHIVES[
        cross.screen.prev.history.old.STUDY
    ],
    cross.STUDY: HISTORY,
    "grade_scale_sets": cross.screen.prev.exchange.HISTORY,
}
ARMS = ("aa", "ac", "ca", "cc", "fa", "fc")
METRICS = (
    "valid",
    "generation_rejected",
    "solver_failed",
    "relation_rejected",
    "complete",
    "full_rule",
    "t1_fail",
    "t2",
    "self_pass",
    "verified",
    "joint",
    "iou_ppm",
    "f1_ppm",
    "cd_um",
)
FOCUS = (
    "joint",
    "verified",
    "complete",
    "full_rule",
    "self_pass",
    "t2",
    "t1_fail",
    "fixed",
)
PAIRS = (
    ("cc", "ac"),
    ("cc", "ca"),
    ("cc", "aa"),
    ("ac", "aa"),
    ("cc", "fc"),
    ("fc", "fa"),
)
GROUPS = {"all": 500, "changed": 23, "miss": 18, "unseen": 111, "novel": 42}


def partition(grades, aa):
    facts = {
        "signed": grades["signed"],
        "kind": grades["kind"],
        "donor": grades["donor"],
        "amount": grades["scores"]["median"]["full"],
        "transfer": aa["complete"],
        "instruction": aa["full_rule"],
        "execution": aa["self_pass"] and aa["directed"],
        "cut": int(not aa["t1_fail"]),
        "joint": aa["joint"],
    }
    active = 1
    out = {}
    for k, v in facts.items():
        active *= int(v)
        out[k] = active
    out["outside_signed"] = int(aa["joint"] and not active)
    out["different_rule"] = int(aa["full_rule"] and not facts["amount"])
    return out


def extract(z, fixed):
    return {**{k: z[k] for k in METRICS}, "fixed": fixed}


def evaluate(items, sig, ref):
    new, parent, free, source, menu, hist, base, previous, grades = items
    if source["plans"]["joint"]["stitches"] != free["drawing"]["geometry"]["stitches"]:
        raise ValueError("Source addresses changed")
    if (
        any(new["input"][k] != sig[k] for k in draw.ARCHIVES)
        or any(previous["input"][k] != sig[k] for k in (*cross.past.PRED, old.STUDY))
        or grades["input"]["boundary_energy_plans"] != sig["boundary_energy_plans"]
        or menu["changed"] != new["changed"]
    ):
        raise ValueError("Input order drift")
    if any(
        hist[k] != previous[k] or hist[k] != grades[k]
        for k in ("unseen", "group", "novel")
    ):
        raise ValueError("Changed split")
    aa = hist["scores"]["aa"]["final"]
    fixed = previous["scores"]["a"]["final"]["free"]["fixed"]
    results = {"aa": extract(aa, fixed)}
    for k, u in (("fa", "aligned"), ("fc", "center")):
        s = menu["scores"][u]
        results[k] = extract(
            s,
            int(
                s["directed"] and s["full_rule"] and s["self_pass"] and not s["t1_fail"]
            ),
        )
    result = {
        **{k: hist[k] for k in ("group", "unseen", "novel")},
        "changed": new["changed"],
        "miss": previous["miss"],
        "flow": partition(grades, aa),
        "scores": results,
        "shift_um": new.get("shift_um", 0),
        "computed": 0,
    }
    if not new["changed"]:
        results.update(dict.fromkeys(("ac", "ca", "cc"), results["aa"]))
        return result
    a = free["rules"]["aligned"]
    c = menu["projection"]["rules"]["center"]
    draw.validate(a, c)
    d = free["drawing"]
    obj = d["geometry"]
    gt = audit.reference(ref)
    target = audit.expected(*gt)
    _, tr, p = audit.initial(d, *gt, None)
    exact = base["exact"]["joint"]
    rules = {"a": a, "c": c}
    proofs = {}
    raw = {}
    if (
        new["a"]["drawing"] != parent["entries"]["a"]["drawing"]
        or new["a"]["solutions"]["a"] != parent["entries"]["a"]["solutions"]["a"]
    ):
        raise ValueError("Prior A drift")
    for k in ("a", "c"):
        item = new[k]
        arms = (k + "a", k + "c")
        scores, proofs[k] = old.prior.assess(item, arms, rules, ref, gt, exact, p)
        result["computed"] += item.get("computed", 0)
        for r in arms:
            z = scores[r]["final"]
            raw[r] = scores[r]["raw"]
            anchored = 0
            if z["valid"]:
                q = cross.restore_pair(item, r[1])[1]
                commands = expand(obj, rules[r[1]])
                correct = audit.score(
                    target, obj["stitches"], commands, tr["correspondence"]
                )["all"]
                if not correct["complete"] or correct["full_rule"] != int(r[1] == "c"):
                    raise ValueError("Lost correction at original address")
                anchored = cross.cell(
                    q,
                    (tr, correct["complete"], correct["full_rule"]),
                    z["self_pass"],
                    z["t1_fail"],
                )["fixed"]
            check = extract(z, anchored)
            if r == "aa" and check != results[r]:
                raise ValueError("Incorrect historical control")
            results[r] = check
    result.update(raw=raw, proof=proofs)
    return result


def tables(rows):
    totals = []
    pairs = []
    flows = []
    for name, n in GROUPS.items():
        sub = [r for r in rows if name == "all" or r[name]]
        if len(sub) != n:
            raise ValueError("Cohort drift")
        flows.append(
            {
                "group": name,
                "n": n,
                **{k: sum(r["flow"][k] for r in sub) for k in rows[0]["flow"]},
            }
        )
        for arm in ARMS:
            scores = [r["scores"][arm] for r in sub]
            totals.append(
                {
                    "group": name,
                    "arm": arm,
                    "n": n,
                    "computed": sum(r["computed"] for r in sub),
                    "max_shift_um": max(r["shift_um"] for r in sub),
                    "sum_shift_um": sum(r["shift_um"] for r in sub),
                    **{k: sum(s[k] for s in scores) for k in scores[0]},
                }
            )
        for k, c in PAIRS:
            for f in FOCUS:
                diff = [r["scores"][k][f] - r["scores"][c][f] for r in sub]
                pairs.append(
                    {
                        "group": name,
                        "arm": k,
                        "control": c,
                        "metric": f,
                        "higher": diff.count(1),
                        "lower": diff.count(-1),
                    }
                )
    a, b = [
        next(r for r in totals if r["group"] == "changed" and r["arm"] == k)
        for k in ("cc", "ac")
    ]
    gate = {
        "joint": int(a["joint"] >= b["joint"] + 5),
        "fixed": int(a["fixed"] >= b["fixed"] + 5),
        "cut": int(a["t1_fail"] <= b["t1_fail"]),
    }
    gate["advance"] = int(all(gate.values()))
    return {
        "early_gather_scores.csv": totals,
        "early_gather_pairs.csv": pairs,
        "early_gather_flow.csv": flows,
        "early_gather_gate.csv": [gate],
    }


def run(root, paired, refs, receipt, full, published):
    meta = read(root / cross.STUDY / "protocol.json")
    if (
        meta["paired"] != digest(paired / "paired.json")
        or meta["refs"] != digest(refs)
        or meta["code"] != digest(Path(cross.__file__))
        or read(root / draw.STUDY / "protocol.json")["code"]
        != digest(Path(draw.__file__))
    ):
        raise ValueError("Source drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(draw.SPEC),
        "paired": meta["paired"],
        "refs": meta["refs"],
        "archives": {draw.STUDY: receipt, **ARCHIVES},
        "modules": [
            digest(Path(v.__file__))
            for v in (store, draw, old, old.prior, cross, audit)
        ],
        "helpers": signature(
            (
                "score_stitch_vertex",
                "score_rule_recovery",
                "free_boundary_lengths",
                "score_stitch_program",
                "solve_local_seam_graph",
                "guard_cut_geometry",
                "run_free_boundary",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

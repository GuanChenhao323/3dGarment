"""Replay frozen S329 results under one instruction-compatible signed correspondence."""

import argparse
import json
from pathlib import Path

from audit_ordered_instructions import annotated, rings
from free_boundary_lengths import restore
from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import grade_boundary_geometry as old
from experiments.structure import simultaneous_transfer as simultaneous
from sewable.gen.stitch_program import compact, expand

store = old.store
audit = old.audit
STUDY = "grade_simultaneous_transfer"
SPEC = Path("docs/simultaneous-transfer.md")
ARMS = ("mode", "emitted", "aligned", "layout", "shift")
ARCHIVES = {
    "command_count_grade": "c1aa92a761c752ee88ef2904ee1b9724f59fa662f7010590b9d0942656ba63fd",
    old.STUDY: "d2c524d9572a07b998d2e8c07093702bb3bae47f1c81189fb9fef5ab7d0ea284",
    old.pred.STUDY: "c9ef49ca4d9d9843587039430f9128fdea83f981bd6e675f2099159a2cdd7c03",
}
STAGES = ("program", "own", "physical", "cut", "joint")


def measure(obj, codes, raw, sol, z, cache):
    sig = compact(sol)
    if sig not in cache:
        q = restore(raw, **sol["step"])
        peak = round(1000 * audit.displacement(raw, q))
        cut = int(bool(audit.failures(q)))
        lengths = {
            tuple(e): q.edge(tuple(e)).length()
            for seam in obj["stitches"]
            for e in seam[:2]
        }
        cache[sig] = (q, peak, cut, lengths)
    q, peak, cut, lengths = cache[sig]
    bad = sum(audit.residual(q, op) > 3 for op in expand(obj, codes))
    if (
        peak > 10000
        or (peak, cut, bad) != (z["peak_um"], z["t1_fail"], z["self_bad"])
        or z["self_pass"] != int(bad == 0)
    ):
        raise ValueError("Changed S329 output")
    return lengths


def evaluate(items, sig, ref):
    earlier, final, draft = items
    if (
        final["input"][old.pred.STUDY] != sig[old.pred.STUDY]
        or any(
            len({s["input"][k] for s in items}) != 1
            for k in ("boundary_energy_plans", "command_count_plans")
        )
        or any(earlier[k] != final[k] for k in ("novel", "unseen", "group"))
    ):
        raise ValueError("Different plans")
    obj = draft["drawing"]["geometry"]
    source = audit.structure(obj)
    truth = audit.expected(*audit.reference(ref))
    ann = annotated(audit.structure(json.loads(ref["geometry_text"])), truth=truth)
    target = {k: rings(ann, k == "sewn") for k in ("sewn", "exact")}
    out = {}
    raw = None
    cache = {}
    for arm in ARMS:
        key = "predicted" if arm == "emitted" else arm
        z = final["scores"]["joint_" + key]
        codes = draft["rules"][key]
        sol = draft["solutions"][key]
        if not z["valid"] or sol["status"] != "ok":
            raise ValueError("Expected valid sealed output")
        pred = annotated(source, ops=codes)
        for scope in ("sewn", "exact"):
            parts = rings(pred, scope == "sewn")
            prog = int(simultaneous.feasible(parts, target[scope]))
            if (
                prog
                != earlier["scores"][arm]["full" if scope == "sewn" else "exact_full"]
            ):
                raise ValueError("Changed S321 score")
            own = prog * z["self_pass"]
            physical = 0
            if prog:
                if raw is None:
                    raw = parse_output(compact(obj), "geometry")[0]
                lengths = measure(obj, codes, raw, sol, z, cache)
                physical = own * int(
                    simultaneous.feasible(parts, target[scope], lengths)
                )
            cut = physical * (1 - z["t1_fail"])
            joint = z["joint"]
            out[arm + "_" + scope] = {
                "program": prog,
                "own": own,
                "physical": physical,
                "cut": cut,
                "joint": joint,
                "own_fail": prog - own,
                "transfer_fail": own - physical,
                "cut_fail": physical - cut,
                "both": cut * joint,
                "opportunity": cut * (1 - joint),
                "joint_only": joint * (1 - cut),
                "incomplete": cut * (1 - z["complete"]),
                "disagreement": cut * (z["complete"] - z["full_rule"]),
                "downstream": cut * (z["full_rule"] - joint),
            }
        if any(out[arm + "_exact"][k] > out[arm + "_sewn"][k] for k in STAGES):
            raise ValueError("Non-nested witness")
    return {**{k: final[k] for k in ("group", "novel", "unseen")}, "scores": out}


def tables(rows):
    scores = []
    moves = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Cohort drift")
        for scope in ("sewn", "exact"):
            for arm in ARMS:
                series = [r["scores"][arm + "_" + scope] for r in sub]
                mode = [r["scores"]["mode_" + scope] for r in sub]
                meta = {"group": g, "scope": scope, "arm": arm}
                scores.append(
                    {
                        **meta,
                        "n": n,
                        **{k: sum(r[k] for r in series) for k in series[0]},
                    }
                )
                if arm == "mode":
                    continue
                for k in STAGES:
                    diff = [r[k] - b[k] for r, b in zip(series, mode, strict=True)]
                    gains = [
                        (r, b)
                        for r, b in zip(series, mode, strict=True)
                        if r["program"] > b["program"]
                    ]
                    moves.append(
                        {
                            **meta,
                            "metric": k,
                            "higher": diff.count(1),
                            "lower": diff.count(-1),
                            "new": len(gains),
                            "retained": sum(r[k] for r, b in gains),
                            "both": sum(r[k] * b[k] for r, b in gains),
                        }
                    )
    a = next(
        r
        for r in scores
        if (r["group"], r["arm"], r["scope"]) == ("all", "aligned", "sewn")
    )
    gate = (
        "ties"
        if a["opportunity"] >= 5
        else "motion"
        if a["own_fail"] >= 5
        else "commands"
    )
    return {
        "simultaneous_transfer_scores.csv": scores,
        "simultaneous_transfer_moves.csv": moves,
        "simultaneous_transfer_gate.csv": [{"next": gate}],
    }


def run(root, paired, refs, full, published):
    cfg = [read(root / k / "protocol.json") for k in ARCHIVES]
    if any(q["paired"] != digest(paired / "paired.json") for q in cfg) or any(
        q["refs"] != digest(refs) for q in cfg[:2]
    ):
        raise ValueError("Population drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "modules": [
            digest(Path(m.__file__)) for m in (store, simultaneous, old, audit)
        ],
        "archives": ARCHIVES,
        "refs": cfg[0]["refs"],
        "paired": cfg[0]["paired"],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "guard_cut_geometry",
                "score_stitch_program",
                "score_rule_recovery",
                "free_boundary_lengths",
                "stitch_topology",
                "score_coupled_images",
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
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

"""Assess timing, projection and correspondence on the sealed crossed drawings."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import draw_joint_conditions as draw
from experiments.structure import grade_count_conditioned as prior
from experiments.structure import grade_simultaneous_transfer as audit
from sewable.gen.stitch_program import compact

store = draw.store
STUDY = "grade_joint_command_draw"
ARMS = ("aa", "am", "ae", "ma", "mm")
METRICS = (
    *prior.stats.METRICS,
    "strict",
    "fixed",
    "harmed",
    "generation_rejected",
    "solver_failed",
    "relation_rejected",
)
PAIRS = (
    ("aa", "ma"),
    ("am", "mm"),
    ("aa", "am"),
    ("aa", "ae"),
    ("aa", "mm"),
    ("aa", "free"),
)
ARCHIVES = {
    audit.old.STUDY: audit.ARCHIVES[audit.old.STUDY],
    audit.STUDY: "a0707dda917bb04fa7a8ac1febb63f2e14f83111f3455bbb62d3dc1be28d3cde",
    **draw.ARCHIVES,
}


def evaluate(items, sig, ref):
    row, history, focus, *inputs = items
    if (
        any(row["input"][k] != sig[k] for k in draw.ARCHIVES)
        or history["input"]["boundary_geometry"] != sig["boundary_geometry"]
        or focus["input"][audit.old.STUDY] != sig[audit.old.STUDY]
    ):
        raise ValueError("Pairing mismatch")
    _, obj, rules = draw.inputs(inputs, sig)
    pfree = parse_output(compact(obj), "geometry")[0]
    truth = prior.audit.reference(ref)
    exact = history["exact"]["joint"]
    if row["changed"] != int(rules["a"] != rules["m"]) or (
        not row["changed"] and not row["same"]
    ):
        raise ValueError("Condition drift")
    proof = {}
    scores = {}
    moved = {}
    for name, entry in row["entries"].items():
        arms = ("aa", "am", "ae") if name == "a" else ("ma", "mm")
        d = entry["drawing"]
        if d["status"] == "ok" and prior.audit.structure(
            d["geometry"]
        ) != prior.audit.structure(obj):
            raise ValueError("Topology drift")
        result, proof[name] = prior.assess(entry, arms, rules, ref, truth, exact, pfree)
        scores.update(result)
        moved[name] = entry["peak_from_free_um"]
    if row["same"]:
        scores.update(ma=scores["aa"], mm=scores["am"])
        moved["m"] = moved["a"]
    if set(scores) != set(ARMS):
        raise ValueError("Missing policy")

    def mapping(k):
        return proof[k].get("initial", {}).get("correspondence")

    same = bool(
        row["same"] or (mapping("a") is not None and mapping("a") == mapping("m"))
    )
    if same and any(
        scores[a]["raw"]["full_rule"] != scores[b]["raw"]["full_rule"]
        for a, b in PAIRS[:2]
    ):
        raise ValueError("Changed rule on unchanged match")
    scores["free"] = {
        "final": {k: history["scores"]["joint_aligned"][k] for k in METRICS}
    }
    return {
        **{k: history[k] for k in ("group", "unseen", "novel")},
        "focus": focus["scores"]["aligned_sewn"]["own_fail"],
        "scores": scores,
        "proof": proof,
        "moved": moved,
        "same": int(same),
        "changed": row["changed"],
        "redrawn": 1 - row["same"],
        "peak_um": row["peak_um"],
        "computed": sum(e.get("computed", 0) for e in row["entries"].values()),
    }


def tables(rows):
    totals = {}
    comparisons = []
    transitions = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42), ("focus", 27)):
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Population drift")
        for k in (*ARMS, "free"):
            for stage in ("final",) if k == "free" else ("raw", "final"):
                stats = {m: sum(r["scores"][k][stage][m] for r in sub) for m in METRICS}
                for m in ("iou_ppm", "f1_ppm", "cd_um"):
                    stats[m + "_sum"] = stats[m]
                    stats[m] = round(stats[m] / n)
                totals[group, k, stage] = {
                    "group": group,
                    "arm": k,
                    "stage": stage,
                    "n": n,
                    **stats,
                }
        for v in (0, 1):
            pop = [r for r in sub if r["same"] == v]
            row = {
                "group": group,
                "same_map": v,
                "n": len(pop),
                "changed": sum(r["changed"] for r in pop),
                "redrawn": sum(r["redrawn"] for r in pop),
                "computed": sum(r["computed"] for r in pop),
                "peak_um": max((r["peak_um"] for r in pop), default=0),
            }
            for m in (
                "joint",
                "verified",
                "complete",
                "full_rule",
                "self_pass",
                "t2",
                "t1_fail",
            ):
                d = [
                    r["scores"]["aa"]["final"][m] - r["scores"]["ma"]["final"][m]
                    for r in pop
                ]
                row[m + "_up"] = d.count(1)
                row[m + "_down"] = d.count(-1)
            transitions.append(row)
        for a, b in PAIRS:
            diff = [
                [
                    r["scores"][a]["final"][m] - r["scores"][b]["final"][m]
                    for m in METRICS
                ]
                for r in sub
            ]
            comparisons.extend(
                {"group": group, "arm": a, "control": b, **r}
                for r in prior.comparison.paired(sub, METRICS, diff)
            )
    a = totals["all", "aa", "final"]
    b = totals["all", "ma", "final"]
    gate = {
        "five": int(a["joint"] >= b["joint"] + 5),
        "free": int(a["joint"] >= totals["all", "free", "final"]["joint"]),
        "cuts": int(a["t1_fail"] <= b["t1_fail"]),
        "shape": int(
            all(a[k] >= b[k] - 500 * 2000 for k in ("iou_ppm_sum", "f1_ppm_sum"))
        ),
        "novel": int(
            totals["novel", "aa", "final"]["joint"]
            >= totals["novel", "ma", "final"]["joint"]
        ),
    }
    lo = next(
        r["lo"]
        for r in comparisons
        if (r["group"], r["arm"], r["control"], r["metric"])
        == ("all", "aa", "ma", "joint")
    )
    return {
        "joint_timing_scores.csv": list(totals.values()),
        "joint_timing_maps.csv": transitions,
        "joint_timing_pairs.csv": comparisons,
        "joint_timing_gate.csv": [
            {**gate, "advance": int(all(gate.values())), "clear": int(lo > 0)}
        ],
    }


def run(root, paired, refs, receipt, full, published):
    cfg = read(root / draw.STUDY / "protocol.json")
    past = read(root / audit.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(draw.__file__))
        or cfg["spec"] != digest(draw.SPEC)
        or cfg["archives"] != draw.ARCHIVES
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["paired"] != past["paired"]
        or past["refs"] != digest(refs)
    ):
        raise ValueError("Source drift")
    tag = {
        "code": digest(Path(__file__)),
        "archives": {draw.STUDY: receipt, **ARCHIVES},
        "paired": cfg["paired"],
        "refs": past["refs"],
        "spec": cfg["spec"],
        "modules": [
            digest(Path(m.__file__))
            for m in (store, draw, prior, prior.audit, prior.stats, prior.comparison)
        ],
        "helpers": signature(
            (
                "run_free_boundary",
                "score_stitch_vertex",
                "grade_port_stream",
                "score_rule_recovery",
                "score_coupled_images",
                "cluster_plan_rules",
                "score_stitch_program",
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

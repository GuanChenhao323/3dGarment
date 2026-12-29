"""Compare the two autonomous drawing pipelines after a separate declaration intervention."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_incident_drawings as prior_grade
from experiments.structure import height_interventions as base

source = prior_grade.draw
draw = base.draw
sup = base.sup
FIXES = base.FIXES
subset = base.subset
simulate = base.simulate
SPEC = Path("docs/incident-interventions.md")
STUDY = "panel_tuple_interventions"
HEIGHT = "af1e2106d8742ee8236ba9ab454874f9002bb34595a8363bd71a9e301f67f1cf"


def evaluate(ref, items, sig):
    arm, method = "incident", "predicted"
    archive, grade, height = items
    if grade["input"][source.STUDY] != sig[source.STUDY]:
        raise ValueError("Different inputs")
    if (
        height["input"]["grade_height_programs"]
        != grade["input"]["grade_height_programs"]
        or height["input"]["draw_height_programs"]
        != archive["input"]["draw_height_programs"]
    ):
        raise ValueError("Stale Height binding")
    if any(grade[k] != height[k] for k in ("group", "novel", "unseen")):
        raise ValueError("Unpaired examples")
    old = height["scores"]
    for k, name in (("raw", "raw"), ("original", "predicted")):
        if old[k] != subset(grade["scores"]["height"][name]):
            raise ValueError("Changed Height")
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
    changed = grade["changed"]["incident_height"]
    if not changed and (
        scores["raw"] != old["raw"] or scores["exact"]["joint"] != old["exact"]["joint"]
    ):
        raise ValueError("Shared layout changed after re-execution")
    return {
        "changed": changed,
        "height": {k: old[k]["joint"] for k in ("original", "exact")},
        **{k: grade[k] for k in ("group", "unseen", "novel")},
        "category": label,
        "scores": scores,
        "proof": proof,
    }


def compare(seq):
    delta = []
    for r in seq:
        a, b = [r["scores"][m]["joint"] - r["height"][m] for m in ("original", "exact")]
        delta.append([a, b, b - a])
    rows = sup.paired(seq, ["original", "exact", "change"], delta)
    for j, z in enumerate(rows):
        z["net"] = sum(v[j] for v in delta)
        for k, tag in enumerate(("shared", "changed")):
            vals = [d[j] for r, d in zip(seq, delta, strict=True) if r["changed"] == k]
            z[tag] = len(vals)
            z[tag + "_net"] = sum(vals)
            z[tag + "_gain"] = sum(x > 0 for x in vals)
            z[tag + "_loss"] = sum(x < 0 for x in vals)
    return rows


def tables(rows):
    output = base.tables("incident", rows)
    contrasts = []
    for group, n in base.SUPPORT.items():
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Wrong population")
        contrasts.extend({"group": group, "n": n, **z} for z in compare(seq))
    output["incident_intervention_contrasts.csv"] = contrasts
    return output


def run(root, paired, refs, archive, grade, full, published):
    arm = "incident"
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
    study = STUDY
    old = read(root / "height_interventions/protocol.json")
    if (
        old["code"] != digest(Path(base.__file__))
        or old["refs"] != protocol["refs"]
        or old["paired"] != protocol["paired"]
    ):
        raise ValueError("Original evaluator changed")
    tag = {
        "arm": arm,
        "archives": {
            source.STUDY: archive,
            prior_grade.STUDY: grade,
            "height_interventions": HEIGHT,
        },
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "refs": protocol["refs"],
        "paired": protocol["paired"],
        "modules": [
            digest(Path(m.__file__))
            for m in (draw, sup, base, source, prior_grade, base.audit)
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
        lambda i, items, sig: evaluate(cohort[i - 1], items, sig),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("grade")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

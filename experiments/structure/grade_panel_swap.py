"""Independent assessment and rematching on the registered projection subset."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import corner_stats as stats
from experiments.structure import project_panel_swap as project
from sewable.gen.stitch_program import compact

STUDY = "panel_swap_outcomes"
screen = project.screen
store = screen.store
draw = screen.draw
grade = draw.source.grade
PAIRED = (*stats.BINARY, "iou_ppm", "f1_ppm", "fixed", "harmed", "lost", "reassigned")


def evaluate(i, items, sig, ref, extend):
    row, pre, corner, hist = items
    if (
        row["input"]["corner_grade"] != sig["corner_grade"]
        or row["input"][draw.STUDY] != pre["input"][draw.STUDY]
        or pre["input"]["corner_draw"] != sig["corner_draw"]
        or pre["input"]["corner_grade"] != sig["corner_grade"]
        or row["selected"] != int(extend or pre["novel"])
    ):
        raise ValueError("Mismatched subset")
    if not row["selected"] and i > 8:
        return {"selected": 0}
    original = draw.entry(corner, "coupled_image")
    p = parse_output(compact(original["drawing"]["geometry"]), "geometry")[0]
    gt = screen.audit.reference(ref)
    scores = {"coupled": hist["scores"]["coupled_image"]}
    proof = {}
    shifts = {"coupled": 0}
    for m in draw.train.MODES:
        proposal = row["entries"][m]
        shifts[m] = proposal["peak_from_free_um"]
        t, proof[m] = grade.assess(
            proposal, ["coupled_image"], original["rules"], ref, gt, pre["exact"], p
        )
        scores[m] = t["coupled_image"]
        if any(scores[m]["raw"][k] != pre["scores"][m][k] for k in screen.FIELDS):
            raise ValueError("Screen changed during projection")
    return {
        "selected": row["selected"],
        **{k: pre[k] for k in ("group", "unseen", "novel", "exact")},
        "scores": scores,
        "proof": proof,
        "shift": shifts,
    }


def tables(rows, extend):
    chosen = [r for r in rows if r["selected"]]
    if len(rows) != 500 or len(chosen) != (500 if extend else 42):
        raise ValueError("Projection population")
    scores = []
    pairs = []
    for g, n in screen.SUPPORT.items():
        if g != "novel" and not extend:
            continue
        seq = [r for r in chosen if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Support")
        for k in screen.MODES:
            scores.extend(stats.summary(g, seq, k, stage) for stage in ("raw", "final"))
        for a, b in screen.CONTRASTS:
            d = [
                [
                    r["scores"][a]["final"][k] - r["scores"][b]["final"][k]
                    for k in PAIRED
                ]
                for r in seq
            ]
            pairs.extend(
                {"group": g, "arm": a, "control": b, **z}
                for z in screen.intervals(seq, PAIRED, d)
            )
    return {"panel_swap_outcomes.csv": scores, "panel_swap_outcome_pairs.csv": pairs}


def run(root, paired, refs, archive, full, published):
    cfg = read(root / project.STUDY / "protocol.json")
    old = read(root / screen.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(project.__file__))
        or old["refs"] != digest(refs)
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["spec"] != digest(draw.SPEC)
    ):
        raise ValueError("Projection drift")
    tag = {
        "archives": {
            project.STUDY: archive,
            screen.STUDY: cfg["screen"],
            "corner_draw": draw.ARCHIVES["corner_draw"],
            "corner_grade": screen.BASE,
        },
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "refs": old["refs"],
        "spec": cfg["spec"],
        "modules": [digest(Path(m.__file__)) for m in (grade, stats, screen)],
        "helpers": signature(
            (
                "grade_neutral_joint",
                "run_free_boundary",
                "score_stitch_vertex",
                "guard_cut_geometry",
                "cluster_plan_rules",
                "score_rule_recovery",
                "rematch_coupled_images",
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
        lambda i, items, sig: evaluate(i, items, sig, pop[i - 1], cfg["extend"]),
        lambda rows: tables(rows, cfg["extend"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

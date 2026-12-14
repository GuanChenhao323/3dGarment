"""Separate group incompatibility, address contamination and amount estimation."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from gather_parameter_groups import band, feasible
from grade_gather_bindings import METHODS
from learn_gather_bindings import resolve
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature


def diagnose(plan, original, targets):
    members = defaultdict(list)
    indices = defaultdict(list)
    for i, t in enumerate(plan["slots"]):
        if t and t[0] == "gather":
            members[t[2]].append(original[i][2])
            if i in targets:
                indices[t[2]].append(i)
    counts = dict.fromkeys(
        (
            "mixed",
            "mixed_seams",
            "conflicted",
            "unchanged_variables",
            "protected_variables",
            "remedian",
            "correct",
            "recovered",
            "damaged",
            "lost",
            "irreconcilable",
            "rescued",
            "still_wrong",
            "clean_loss",
            "mixed_loss",
        ),
        0,
    )
    counts["unchanged_variables"] = len({x for vals in members.values() for x in vals})
    for key, xs in members.items():
        value = plan["values"][key]
        if median(xs) != value:
            raise ValueError("Different aggregation")
        counts["protected_variables"] += len(set(xs))
        active = indices[key]
        if not active:
            continue
        dirty = len(active) != len(xs)
        counts["mixed"] += dirty
        counts["mixed_seams"] += dirty * len(active)
        clean = median(original[i][2] for i in active)
        ok = feasible([key] * len(active), [band(*targets[i]) for i in active])
        counts["conflicted"] += int(not ok)
        for i in active:
            r, l = targets[i]
            was, now, filtered = [
                abs(v - r) * l / r <= 3 for v in (original[i][2], value, clean)
            ]
            counts["correct"] += now
            counts["remedian"] += filtered
            counts["recovered"] += filtered and not now
            counts["damaged"] += now and not filtered
            if was and not now:
                counts["lost"] += 1
                counts["mixed_loss" if dirty else "clean_loss"] += 1
                counts[
                    "irreconcilable"
                    if not ok
                    else "rescued"
                    if filtered
                    else "still_wrong"
                ] += 1
    return counts


def run(paired, refs, draw, grade, bound, scored, out, first):
    dm, df = inputs(draw, "all", "draw_role_amount")
    gm, gf = inputs(grade, "all", "grade_role_amount")
    bm, bf = inputs(bound, "all", "bind_generated_gathers")
    sm, sf = inputs(scored, "all", "grade_gather_bindings")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and gm["refs"] == sm["refs"] == digest(refs)
        and dm["paired"] == digest(paired / "paired.json")
        and gm["source"] == bm["draw"] == digest(draw / "all/done.json")
        and sm["grade"] == digest(grade / "all/done.json")
        and sm["bound"] == digest(bound / "all/done.json")
    ):
        raise ValueError("Study drift")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_gather_bindings",
                    "learn_gather_bindings",
                    "gather_parameter_groups",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "score_coupled_images",
                    "draw_port_stream",
                )
            ),
            "scored": digest(scored / "all/done.json"),
            "paired": digest(paired / "paired.json"),
        },
    )
    pilot = None if first else inputs(out, "first", "trace_gather_bindings")[1]
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            row = checked(out, pilot, i)
        else:
            g, b, s = (
                checked(grade, gf, i),
                checked(bound, bf, i),
                checked(scored, sf, i),
            )
            if g["design"] != ref["design_id"] or g["input"] != b["input"]:
                raise ValueError("Unexpected input")
            plans = b["plans"]
            targets = {}
            original = []
            if plans:
                original = resolve(plans["independent"])
                truth = expected(*reference(ref))
                links = g["proof"][checked(draw, df, i)["entry"]["owners"]["learned"]][
                    "initial"
                ]["correspondence"]
                for j, (link, t) in enumerate(zip(links, original, strict=True)):
                    if link["source"] != "gt_match" or not t or t[0] != "gather":
                        continue
                    a, z = link["gt"]
                    kind, donor, r, l = truth[pair(a, z)]
                    if kind == "gather" and int(tuple(a) != donor) == t[1]:
                        targets[j] = r, l
            row = {"rank": i, "source": stamp, "support": g["support"], "methods": {}}
            for m in METHODS:
                counts = diagnose(plans.get(m, {"slots": []}), original, targets)
                if len(targets) != s["matched"]["seams"] or any(
                    counts[k] != s["matched"]["methods"][m][k]
                    for k in ("correct", "lost")
                ):
                    raise ValueError("Baseline mismatch")
                row["methods"][m] = counts
            record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
    table = []
    for t in ("all", "seen", "unseen"):
        for m in METHODS:
            seq = [r["methods"][m] for r in rows if t in ("all", r["support"])]
            if seq:
                table.append(
                    dict(
                        support=t,
                        method=m,
                        n=len(seq),
                        **{k: sum(z[k] for z in seq) for k in seq[0]},
                    )
                )
    finish(out, "first" if first else "all", files, {"scores.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "bound", "scored", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

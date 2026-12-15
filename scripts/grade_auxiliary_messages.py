"""Score both constant-message interventions independently of the primary replay."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_auxiliary_messages import ARMS, POLICIES
from draw_port_stream import checked
from evaluate_planned_stitches import examine
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure


def assess_entry(row, arm, truth, target, labels, exact):
    drawing = row["drawings"][arm]
    entry = {"drawing": drawing}
    # Preserve the frozen evaluator. Its three request positions are equal,
    # measured and predicted. Use the second for the auxiliary model.
    if drawing["status"] == "ok":
        for k, src in (("solutions", row["solutions"][arm]), ("codes", row["codes"])):
            if set(src) != set(POLICIES):
                raise ValueError("Missing blind policy")
            entry[k] = {
                "equal": src["equal"],
                "measured": src["auxiliary"],
                "predicted": src["program"],
            }
    scores, proof = examine(entry, truth, target, labels, exact)
    for z in [scores] + ([proof["final"]] if "final" in proof else []):
        z["auxiliary"] = z.pop("measured")
        z["program"] = z.pop("predicted")
    if set(scores) != {"raw", "declared", *POLICIES}:
        raise ValueError("Incomplete control")
    return scores, proof


def run(paired, refs, root, out, first):
    part = "first" if first else "all"
    gm, gf = inputs(root / "grade", "all", "grade_boundary_bundles")
    dm, df = inputs(root / "messages_draw", part, "draw_edge_messages")
    am, af = inputs(root / "auxiliary_draw", part, "draw_auxiliary_messages")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and not dm["smoke"]
        and am["paired"] == dm["paired"] == digest(paired / "paired.json")
        and gm["refs"] == digest(refs)
        and gm["decoded"] == digest(root / "blind/protocol.json")
        and am["draw"] == digest(root / "messages_draw/protocol.json")
        and dm["blind"] == digest(root / "blind/all/done.json")
    ):
        raise ValueError("Changed evaluation inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "draw_auxiliary_messages",
                    "draw_port_stream",
                    "evaluate_planned_stitches",
                    "grade_boundary_bundles",
                    "grade_port_stream",
                    "grade_stitch_vertex",
                    "guard_cut_geometry",
                    "run_free_boundary",
                    "score_coupled_images",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                    "stitch_topology",
                )
            ),
            "grade": digest(root / "grade/all/done.json"),
            "draw": digest(root / "auxiliary_draw/protocol.json"),
            "refs": gm["refs"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_auxiliary_messages")[1]
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        k = f"case_{i:03d}.json"
        g = checked(root / "grade", gf, i)
        old = checked(root / "messages_draw", df, i)
        d = checked(root / "auxiliary_draw", af, i)
        if (
            old["blind"] != g["input"]
            or d["input"] != df[k]
            or old["codes"]["program"] != d["codes"]["program"]
        ):
            raise ValueError("Pair drift")
        if pilot and i <= 120:
            row = checked(out, pilot, i)
            if row["input"] != af[k] or row["grade"] != gf[k]:
                raise ValueError("Pilot changed")
        else:
            truth = reference(ref)
            labels = expected(*truth)
            target = contour_key(*structure(json.loads(ref["geometry_text"])))
            row = {
                "rank": i,
                "source": stamp,
                "input": af[k],
                "grade": gf[k],
                "tags": g["tags"],
                "results": {},
                "proof": {},
            }
            for arm in ARMS:
                scores, proof = assess_entry(
                    d, arm, truth, target, labels, g["results"]["joint"]["exact"]
                )
                for m, v in scores.items():
                    if v["joint"] != v["verified"] * v["own"] * v["full_rule"]:
                        raise ValueError("Bad accounting")
                    row["results"][arm + "_" + m] = v
                row["proof"][arm] = proof
            record_json(out / k, row)
        files[k] = digest(out / k)
        if i % 25 == 0:
            print(i, flush=True)
    if len(files) != (8 if first else 388):
        raise ValueError("Lost designs")
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

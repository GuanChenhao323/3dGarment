"""Compare direction predictions learned from measured or program labels at fixed amount."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RULES, evaluate
from part_role_control import SLOTS, change, source
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import reference
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

KEYS = (
    "t2",
    "verified",
    "exact_verified",
    "over",
    "fixed",
    "harmed",
    "iou_ppm",
    "f1_ppm",
)
COUNTS = ("changed", "removed", "added", "reversed")


def summarize(rows):
    tables = []
    tests = []
    for tag, g in groups(rows):
        for m in SLOTS.values():
            values = [r[m] for r in g]
            delta = np.array(
                [[v["declared"][k] - v["measured"][k] for k in KEYS] for v in values],
                float,
            )
            delta[:, -2:] /= 1e6
            for k, col, ci in zip(KEYS, delta.T, interval(delta), strict=True):
                tests.append(
                    {**effect(tag, "declared", "measured", k, col, ci), "policy": m}
                )
            for arm in ("declared", "measured"):
                tables.append(
                    {
                        "support": tag,
                        "method": m,
                        "n": len(g),
                        "policy": arm,
                        "different": sum(int(v["changed"] > 0) for v in values),
                        **{k: sum(v[k] for v in values) for k in COUNTS},
                        **aggregate([v[arm] for v in values], FIELDS),
                    }
                )
    return {"summary.csv": tables, "pairs.csv": tests}


def validate(old, entry, solution):
    if entry is None:
        if solution is not None:
            raise ValueError("Solution without valid geometry")
        return dict.fromkeys(COUNTS, 0)
    delta = change(old, entry["new"])
    if any(entry[k] != v for k, v in delta.items()) or bool(delta["changed"]) != (
        solution is not None
    ):
        raise ValueError("Missing or unnecessary solve")
    return delta


def run(paired, refs, base, draw, grade, labels, out, first):
    part = "first" if first else "all"
    n = 8 if first else 500
    solved = labels / "solved"
    gm, gf = inputs(grade, part, "verify_part_aux")
    dm, df = inputs(draw, "all", "verify_part_aux")
    lm, lf = inputs(labels, part + "_labels", "part_role_control")
    sm, sf = inputs(solved, part, "part_role_control")
    _, bf = prior(base)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or gm["input"] != digest(draw / "protocol.json")
        or gm["refs"] != digest(refs)
        or dm["paired"] != digest(paired / "paired.json")
        or lm["base"] != digest(base / "all/done.json")
        or lm["draw"] != digest(draw / "all/done.json")
        or sm["input"] != digest(labels / "protocol.json")
        or read(solved / ("input_" + part + ".json"))["input"]
        != digest(labels / (part + "_labels") / "done.json")
    ):
        raise ValueError("Changed roles")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **gm["helpers"],
                **signature(
                    (
                        "part_role_control",
                        "compare_vertex_transfer",
                        "grade_direct_control",
                        "grade_port_stream",
                        "score_stitch_program",
                        "score_coupled_images",
                        "summarize_visual_mates",
                        "score_joint_runs",
                    )
                ),
            },
            "grade": digest(grade / "protocol.json"),
            "pred": digest(solved / "protocol.json"),
            "refs": gm["refs"],
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {
            "source": stamp,
            "input": digest(grade / part / "done.json"),
            "solved": digest(solved / part / "done.json"),
        },
    )
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        dst = out / f"case_{i:03d}.json"
        d, g, b, l, s = [
            checked(root, h, i)
            for root, h in (
                (draw, df),
                (grade, gf),
                (base, bf),
                (labels, lf),
                (solved, sf),
            )
        ]
        if not (
            g["input"] == l["input"] == df[dst.name]
            and s["input"] == lf[dst.name]
            and d["old"] == bf[dst.name]
        ):
            raise ValueError("Misaligned controls")
        row = {
            "rank": i,
            "unseen": g["unseen"],
            "source": stamp,
            "input": gf[dst.name],
            "solved": sf[dst.name],
        }
        proofs = {}
        cache = {}
        for slot, m in SLOTS.items():
            key = d["use"][slot]
            drawing, old = source(d, b, key)
            entry = l["interventions"].get(key)
            sol = s["solutions"].get(key)
            if (entry is not None) != (drawing["status"] == "ok"):
                raise ValueError("Missing label")
            counts = validate(old, entry, sol)
            orig = g["scores"][slot]
            direct = orig["program_fixed"]
            if sol is None:
                control = direct
            else:
                if key not in cache:
                    stats, proof = evaluate(
                        ref,
                        contour_key(*structure(json.loads(ref["geometry_text"]))),
                        reference(ref),
                        {"drawing": drawing, "solutions": dict.fromkeys(RULES, sol)},
                        g["exact"][slot],
                    )
                    if stats["raw"] != orig["raw"]:
                        raise ValueError("Changed drawing")
                    cache[key] = stats["measured"]
                    proofs[key] = proof["measured"]
                control = cache[key]
            row[m] = {**counts, "declared": direct, "measured": control}
        record_json(dst, {**row, "proof": json.loads(json.dumps(proofs))})
        files[dst.name] = digest(dst)
        rows.append(row)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "draw", "grade", "labels", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

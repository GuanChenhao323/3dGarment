"""Paired development check using independent, program-derived reference intents."""

import argparse
import json
from pathlib import Path

from direct_gather_mode import finish
from draw_contact_continuations import MODES, SIZE, SOURCES, candidates
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RULES, evaluate
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact

PAIRS = (("fixed", "post"), ("separate", "equal"))
METRICS = ("verified", "complete", "over", "matched", "t1_fail", "f1_ppm", "iou_ppm")


def grade(entry, ref, target, truth, exact):
    if entry["status"] != "ok":
        if entry["status"] not in ("limit", "empty", "generation_rejected", "overflow"):
            raise ValueError("Unknown rejection")
        z = {**dict.fromkeys(FIELDS, 0), "generation_rejected": 1}
        return dict.fromkeys(MODES, z), {"rejection": entry["status"]}
    results = {}
    trace = {}
    for k, names in (
        ("free", ("post", "fixed")),
        ("equal", ("equal",)),
        ("separate", ("separate",)),
    ):
        d = entry["drafts"][k]
        steps = entry["steps"]
        solutions = dict.fromkeys(RULES, steps[names[0]])
        solutions["program"] = steps[names[-1]]
        res, tr = evaluate(
            ref, target, truth, {"drawing": d, "solutions": solutions}, exact
        )
        results[names[0]] = res["equal"]
        results[names[-1]] = res["program"]
        trace[k] = {
            "unprojected": res["raw"],
            "correspondence": tr["initial"],
            "after": {names[0]: tr["equal"], names[-1]: tr["program"]},
        }
    for m in MODES:
        if results[m]["valid"] and results[m]["verified"] > results[m]["complete"]:
            raise ValueError("Unverified match")
    return results, trace


def compare(a, b, keys):
    rows = []
    for k in METRICS:
        diff = [x[k] - y[k] for x, y in zip(a, b, strict=True)]
        rows.append(
            {
                **keys,
                "metric": k,
                "higher": sum(d > 0 for d in diff),
                "lower": sum(d < 0 for d in diff),
                "tied": diff.count(0),
                "total": sum(diff),
            }
        )
    return rows


def tables(rows):
    table = []
    moves = []
    for s in SOURCES:
        each = {m: [r["scores"][s][m] for r in rows] for m in MODES}
        for m in MODES:
            table.append(
                {
                    "support": "all",
                    "method": s,
                    "rule": m,
                    "n": len(rows),
                    **aggregate(each[m], FIELDS),
                }
            )
        for m, k in PAIRS:
            moves.extend(
                compare(
                    each[m],
                    each[k],
                    {
                        "support": "all",
                        "method": s,
                        "rule": m,
                        "base": s,
                        "control": k,
                        "n": len(rows),
                    },
                )
            )
    for s in ("beam", "nearest"):
        for m in ("equal", "separate"):
            moves.extend(
                compare(
                    [r["scores"]["image"][m] for r in rows],
                    [r["scores"][s][m] for r in rows],
                    {
                        "support": "all",
                        "method": "image",
                        "rule": m,
                        "base": s,
                        "control": m,
                        "n": len(rows),
                    },
                )
            )
    return {"scores.csv": table, "moves.csv": moves}


def run(paired, refs, full, draw, out, first):
    part = "first" if first else "all"
    meta = read(draw / "protocol.json")
    src = read(draw / part / "done.json")
    before = read(full / "all/done.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["paired"] != digest(paired / "paired.json")
        or meta["full"] != digest(full / "all/done.json")
        or meta["code"]
        != digest(Path(__file__).with_name("draw_contact_continuations.py"))
        or meta["helpers"] != signature(meta["helpers"])
        or src["source"] != digest(draw / "protocol.json")
    ):
        raise ValueError("Changed drawings")
    cases = cohort(paired, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "source": src["source"],
            "code": digest(Path(__file__)),
            "refs": digest(refs),
            "helpers": signature(
                (
                    "grade_port_stream",
                    "run_free_boundary",
                    "grade_direct_control",
                    "score_stitch_vertex",
                    "score_stitch_program",
                    "score_coupled_images",
                    "guard_cut_geometry",
                )
            ),
            "eval": [
                digest(Path("sewable/eval") / f)
                for f in ("metrics.py", "sewability.py")
            ],
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot missing")
    saved = {}
    rows = []
    for i in range(1, 1 + (8 if first else SIZE)):
        info = checked(draw, src["files"], i)
        name = f"case_{i:03d}.json"
        old = f"internal_{i:03d}.json"
        if not info["input"] == digest(full / old) == before["files"][old]:
            raise ValueError("Different candidate")
        dest = out / name
        if not first and i <= 8:
            checked(out, pilot["files"], i)
        else:
            acts = candidates(read(full / old))
            ref = cases[i - 1]
            truth = reference(ref)
            target = contour_key(*structure(json.loads(ref["geometry_text"])))
            scores = {}
            proofs = {}
            for m in SOURCES:
                owner = info["owners"][m]
                if acts[owner] != acts[m]:
                    raise ValueError("Wrong owner")
                if owner == m:
                    exact = int(
                        acts[m] is not None and contour_key(*shape(acts[m])) == target
                    )
                    scores[m], proofs[m] = grade(
                        info["entries"][m], ref, target, truth, exact
                    )
                else:
                    scores[m] = scores[owner]
            record_json(
                dest,
                json.loads(
                    compact(
                        {
                            "rank": i,
                            "source": stamp,
                            "design": ref["design_id"],
                            "input": src["files"][name],
                            "scores": scores,
                            "proofs": proofs,
                        }
                    )
                ),
            )
        row = read(dest)
        if (
            row["input"] != src["files"][name]
            or row["design"] != cases[i - 1]["design_id"]
        ):
            raise ValueError("Reference drift")
        rows.append(row)
        saved[name] = digest(dest)
        if i % 8 == 0:
            print(i, flush=True)
    if len(saved) != len(src["files"]):
        raise ValueError("Missing input")
    finish(out, part, saved, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "full", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

"""Independently verify each new solution and cross-check reused entries."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_forest_programs import batch
from draw_interval_programs import READERS, SPEC
from draw_port_stream import checked
from grade_forest_programs import verifier
from grade_neutral_joint import EXTRA, FIELDS
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from repeat_typed_grade import ALL
from run_free_boundary import mapping_of
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from score_stitch_vertex import grade as initial
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import expand

PRIOR = ("original", "pair", "mode", "equal", "m_mode", "raw", "declared")
SOURCES = {
    "forest_patterns": "draw_forest_programs",
    "forest_verification": "grade_forest_programs",
    "interval_drawings": "draw_interval_programs",
    "interval_grade": "grade_interval_neighbors",
    "interval_predictions": "predict_interval_neighbors",
}


def evaluate(ref, drafts, old, row, blind, pilot):
    records = drafts["entries"] + row["fresh"]
    saved = {}
    needed = set()
    for s in ALL:
        for k, j in drafts["runs"][s].items():
            z = old["scores"][s][k]
            if saved.setdefault(j, z) != z:
                raise ValueError("Inconsistent old grade")
        base = drafts["runs"][s]["original"]
        if pilot:
            needed.add(base)
        for k in READERS:
            j = row["runs"][s][k]
            e = records[j]
            if (
                e["draft"] != records[base]["draft"]
                or e["rules"] != blind["runs"]["typed_" + s][k]
            ):
                raise ValueError("Wrong treatment")
            needed.add(j)
    if not set(range(len(drafts["entries"]), len(records))) <= needed:
        raise ValueError("Unaccounted draw")
    truth = reference(ref)
    target = expected(*truth)
    shape = contour_key(*structure(json.loads(ref["geometry_text"])))
    proofs = {}
    for u, d in enumerate(drafts["drawings"]):
        selected = [
            j
            for j in sorted(needed)
            if records[j]["draft"] == u and (pilot or j not in saved)
        ]
        if not selected:
            continue
        if d["status"] != "ok":
            for j in selected:
                if records[j]["solution"]["status"] != "generation_rejected":
                    raise ValueError("Lost rejection")
                saved[j] = {
                    **dict.fromkeys((*FIELDS, *EXTRA), 0),
                    "generation_rejected": 1,
                }
            continue
        obj = d["geometry"]
        exact = int(contour_key(*structure(obj)) == shape)
        base, tr, p = initial(d, *truth, None)
        if json.loads(json.dumps(tr)) != old["proofs"][u]["initial"]:
            raise ValueError("Changed initial mapping")
        trace = as_trace(tr)
        meta = {"final": {}}
        check = verifier(
            p,
            mapping_of(p, ref, trace),
            trace,
            base,
            failures(p),
            exact,
            {},
            meta,
            target,
            obj,
        )
        for j in selected:
            e = records[j]
            z = check(e["solution"], expand(obj, e["rules"]), str(j))
            if saved.setdefault(j, z) != z:
                raise ValueError("Changed previous check")
        proofs[str(u)] = meta
    return {
        s: {
            **{k: old["scores"][s][k] for k in PRIOR},
            **{k: saved[j] for k, j in row["runs"][s].items()},
        }
        for s in ALL
    }, proofs


def run(root, paired, refs, first, replay):
    private(root)
    files = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in files}
    v = files["forest_verification"][0]
    m = files["interval_drawings"][0]
    g = files["interval_grade"][0]
    if (
        m["spec"] != digest(SPEC)
        or m["drafts"] != hashes["forest_patterns"]
        or m["predictions"] != hashes["interval_predictions"]
        or g["inputs"]["interval_predictions"] != m["predictions"]
        or v["origin"] != digest(root / "forest_patterns/protocol.json")
        or not v["paired"]
        == m["paired"]
        == g["paired"]
        == digest(paired / "paired.json")
        or not digest(refs) == v["refs"] == g["refs"]
    ):
        raise ValueError("Different cohort")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *SOURCES.values(),
                "grade_neutral_joint",
                "run_free_boundary",
                "score_rule_recovery",
                "guard_cut_geometry",
                "grade_stitch_vertex",
                "score_stitch_vertex",
                "score_coupled_images",
                "stitch_topology",
                "score_stitch_program",
            )
        ),
        "inputs": hashes,
        "spec": digest(SPEC),
        "refs": v["refs"],
        "paired": v["paired"],
    }
    truth = cohort(paired, refs)

    def one(i):
        name = f"case_{i:03d}.json"
        ids = {k: f[name] for k, (_, f) in files.items()}
        d, old, row, grade, blind = [
            checked(root / k, f, i) for k, (_, f) in files.items()
        ]
        if (
            row["input"] != [ids["forest_patterns"], ids["interval_predictions"]]
            or old["input"][0] != ids["forest_patterns"]
            or grade["input"]["interval_predictions"] != ids["interval_predictions"]
            or any(old[k] != grade[k] for k in ("unseen", "novel", "group"))
        ):
            raise ValueError("Not paired")
        scores, proofs = evaluate(truth[i - 1], d, old, row, blind, i in PILOT)
        ordered = {
            s: {
                k: grade["results"]["typed_" + s][k]["level"]
                for k in ("joint", "original")
            }
            for s in ALL
        }
        return {
            "input": ids,
            **{k: grade[k] for k in ("unseen", "novel", "group")},
            "ordered": ordered,
            "scores": scores,
            "proofs": proofs,
            "fresh": len(row["fresh"]),
        }

    batch(root / "interval_verification", meta, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

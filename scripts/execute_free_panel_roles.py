"""Apply the original Free projection and verifier to the four preselected policies."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_forest_programs import batch
from draw_interval_programs import READERS, project
from draw_port_stream import checked
from grade_free_panel_roles import PRED
from grade_interval_programs import evaluate
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from repeat_typed_grade import ALL
from score_coupled_images import cohort
from seam_fragments import signature
from trace_command_transfer import LABELS, SOURCES

PLAN = Path("docs/free-panel-execution.md")
POLICIES = ("shape", "edge", "panel", "shift")
# The archived projector and verifier accept four named operation arrays.
# Only adapt their field names, never the drawing, operations or objective.
SLOTS = dict(zip(READERS, POLICIES, strict=True))
CHECK = (
    "free_panel_scores",
    "grade_free_panel_roles",
    "dea4aa8ff395f6063d35b1bb6d64a2823347318dd7c79a45b20e7724486773b9",
)


def adapt(d, p):
    out = {}
    for s in ALL:
        u = p["runs"][s]
        b = {}
        for m in ("original", "mode"):
            e = d["entries"][d["runs"][s][m]]
            if u != e["draft"]:
                raise ValueError("Unpaired drawing")
            b[m] = e["rules"]
        z = p["results"][str(u)]
        if "failed" in z:
            if d["drawings"][u]["status"] != z["failed"]:
                raise ValueError("Rejection changed")
            codes = {key: [] for key in POLICIES}
        else:
            codes = z["commands"]
        out["typed_" + s] = {**b, **{k: codes[v] for k, v in SLOTS.items()}}
    return {"runs": out}


def run(root, paired, refs, first, replay, grade):
    private(root)
    records = [SOURCES[2], PRED]
    drawings = root / "free_panel_solutions"
    if grade:
        records.extend(
            [
                SOURCES[3],
                CHECK,
                (
                    "free_panel_solutions",
                    Path(__file__).stem,
                    digest(drawings / "all/done.json"),
                ),
            ]
        )
    files = []
    for k, script, h in records:
        folder = root / k
        meta, idx = inputs(folder, "all", script)
        if (
            digest(folder / "all/done.json") != h
            or "paired" in meta
            and meta["paired"] != digest(paired / "paired.json")
            or "refs" in meta
            and meta["refs"] != digest(refs)
        ):
            raise ValueError("Changed archive")
        files.append(idx)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "draw_interval_programs",
                "grade_interval_programs",
                "draw_forest_programs",
                "grade_forest_programs",
                "grade_neutral_joint",
                "grade_free_panel_roles",
                "predict_receiver",
                "free_pair_readout",
                "free_boundary_lengths",
                "run_free_boundary",
                "guard_cut_geometry",
                "score_rule_recovery",
                "score_stitch_vertex",
                "score_coupled_images",
                "repeat_typed_grade",
                "trace_command_transfer",
            )
        ),
        "plan": digest(PLAN),
        "origins": [h for _, _, h in records],
        "slots": SLOTS,
    }
    if grade:
        stamp["refs"] = digest(refs)
        truth = cohort(paired, refs)

    def one(i):
        rows = [
            checked(root / k, idx, i)
            for (k, _, _), idx in zip(records, files, strict=True)
        ]
        keys = [f[f"case_{i:03d}.json"] for f in files]
        d, p = rows[:2]
        if p["input"][0] != keys[0]:
            raise ValueError("Changed source")
        blind = adapt(d, p)
        if not grade:
            return {"input": keys, **project(d, blind)}
        g, c, sol = rows[2:]
        if (
            sol["input"] != keys[:2]
            or c["input"][1:] != [keys[0], keys[2], keys[1]]
            or g["input"][0] != keys[0]
        ):
            raise ValueError("Unpaired checks")
        scores, proof = evaluate(truth[i - 1], d, g, sol, blind, i in PILOT)
        runs = {}
        for s, arms in scores.items():
            runs[s] = {SLOTS.get(k, k): v for k, v in arms.items()}
            for k in POLICIES:
                z = runs[s][k]
                if z["full_rule"] != c["scores"][s][k]["mapped_full"] and z["valid"]:
                    raise ValueError("Program drift")
        return {
            "input": keys,
            **{k: c[k] for k in LABELS},
            "runs": runs,
            "proof": proof,
            "new": len(sol["fresh"]),
        }

    batch(
        root / "free_panel_execution" if grade else drawings, stamp, first, one, replay
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay", "grade"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

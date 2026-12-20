"""Project and rematch the anonymous structure and context amount choices."""

import argparse
from pathlib import Path

from anonymous_role_amounts import MEASURES, MODES
from compare_vertex_transfer import inputs
from draw_forest_programs import batch
from draw_interval_programs import READERS, project
from draw_port_stream import checked
from grade_interval_programs import evaluate
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from repeat_typed_grade import ALL
from score_coupled_images import cohort
from seam_fragments import signature
from trace_command_transfer import LABELS, SOURCES

PLAN = Path("docs/anonymous-execution.md")
PRIOR = (
    "free_panel_solutions",
    "execute_free_panel_roles",
    "aee0b63ae13e2b9c39660385ae7a6bb43636ad240548957d27e8cb4828b4c8f0",
)
AMOUNTS = (
    "panel_num_blind",
    "anonymous_role_amounts",
    "578eead0107311b31cc9a846be27ee3c6fe37f5ff8dacd82465aaa3c6959d7be",
)
SCORES = (
    "panel_num_grade",
    "anonymous_role_amounts",
    "f577e3842dee6937a821f88a526bc277812ac4b6f9a3864e157f61a1b6183a31",
)
SLOTS = dict(zip(READERS, ("structure", "context", "original", "mode"), strict=True))
BLIND = (SOURCES[2], AMOUNTS, PRIOR)


def adapt(d, p):
    runs = {}
    for s in ALL:
        v = p["runs"][s]
        pair = {m: d["entries"][d["runs"][s][m]]["rules"] for m in ("original", "mode")}
        u = d["entries"][d["runs"][s]["original"]]["draft"]
        if v is None:
            if d["drawings"][u]["status"] == "ok":
                raise ValueError("Missing proposals")
            options = {"structure": [], "context": []}
        else:
            if u != v["draft"] or pair["original"] != v["original"]["original"]:
                raise ValueError("Wrong amount draft")
            options = v["panel"]
        ops = {**options, **pair}
        runs["typed_" + s] = {**pair, **{k: ops[m] for k, m in SLOTS.items()}}
    return {"runs": runs}


def reuse(d, prior, blind):
    n = len(d["entries"])
    combined = d["entries"] + prior["fresh"]
    z = project({**d, "entries": combined}, blind)
    table = combined + z["fresh"]
    needed = sorted({j for ids in z["runs"].values() for j in ids.values() if j >= n})
    lut = {j: i + n for i, j in enumerate(needed)}
    return {
        "fresh": [table[j] for j in needed],
        "runs": {
            s: {k: lut.get(j, j) for k, j in arm.items()}
            for s, arm in z["runs"].items()
        },
        "new": len(z["fresh"]),
    }


def run(root, paired, refs, first, replay, grade):
    private(root)
    records = list(BLIND)
    drawings = root / "role_num_solutions"
    if grade:
        records.extend(
            [
                SOURCES[3],
                SCORES,
                (
                    "role_num_solutions",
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
                "anonymous_role_amounts",
                "draw_interval_programs",
                "grade_interval_programs",
                "draw_forest_programs",
                "grade_forest_programs",
                "grade_neutral_joint",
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
        d, p, prior = rows[:3]
        if p["input"][0] != keys[0] or p["input"] != prior["input"]:
            raise ValueError("Different proposals")
        blind = adapt(d, p)
        if not grade:
            return {"input": keys, **reuse(d, prior, blind)}
        g, c, sol = rows[3:]
        if (
            sol["input"] != keys[:3]
            or c["input"][:3] != [*p["input"], keys[3]]
            or c["input"][-1] != keys[1]
            or g["input"][0] != keys[0]
        ):
            raise ValueError("Different grades")
        scores, proof = evaluate(truth[i - 1], d, g, sol, blind, i in PILOT)
        runs = {}
        for s, arms in scores.items():
            runs[s] = {}
            for slot, k in SLOTS.items():
                z = arms[slot]
                if k in MODES:
                    metrics = c["scores"][s]["panel"][k]
                    if z["valid"] and (
                        z["full_rule"] != metrics[MEASURES.index("mapped")]
                        or z["hits"] != metrics[MEASURES.index("correct")]
                    ):
                        raise ValueError("Changed mapping")
                elif z != g["scores"][s][k]:
                    raise ValueError("Changed control")
                runs[s][k] = z
        return {
            "input": keys,
            **{k: c[k] for k in LABELS},
            "runs": runs,
            "proof": proof,
            "new": sol["new"],
        }

    batch(root / "role_num_execution" if grade else drawings, stamp, first, one, replay)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("first", "replay", "grade"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

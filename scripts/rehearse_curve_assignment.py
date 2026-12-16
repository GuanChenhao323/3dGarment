"""Check the new scorer on already published outline pilots without producing new records."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_curve_assignment import solve_once
from draw_port_stream import checked
from grade_curve_assignment import SOURCES, grade, tables
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from verify_relative_outlines import tables as former_tables

from sewable.gen.stitch_program import compact


def run(paired, refs, root):
    private(root)
    archives = {k: v for k, v in SOURCES.items() if k != "curve_draw"}
    archives.update(
        draw_outlines="draw_relative_outlines",
        project_outlines="project_relative_outlines",
    )
    files = {}
    for k, v in archives.items():
        meta, files[k] = inputs(root / k, "all", v)
        if k == "verify_outlines" and (
            meta["paired"] != digest(paired / "paired.json")
            or meta["refs"] != digest(refs)
        ):
            raise ValueError("Changed labels")
    truth = cohort(paired, refs)
    old = []
    rows = []
    mapping = {"graph": "relative", "shape": "individual", "free": "free"}
    for i in PILOT:
        name = f"case_{i:03d}.json"
        data = {k: checked(root / k, f, i) for k, f in files.items()}
        sig = {k: f[name] for k, f in files.items()}
        base = data["draw"]
        projection = data["project_outlines"]
        drawn = data["draw_outlines"]
        if projection["input"] != [sig["draw"], sig["draw_outlines"]]:
            raise ValueError("Different geometry")
        outputs = {}
        for m in ("shape", "graph"):
            alias = mapping[m]
            r = drawn["outputs"][alias]
            solution = json.loads(
                compact(solve_once(r["closed"]["drawing"], projection["rules"]))
            )
            if solution != projection["solutions"][alias]:
                raise ValueError("Changed previous solution")
            outputs[m] = {**r, "solution": solution}
        data["curve_draw"] = {
            "input": [sig["draw"], base["input"]],
            "rules": projection["rules"],
            "outputs": outputs,
        }
        scores, raw, _ = grade(data, sig, truth[i - 1])
        prev = data["verify_outlines"]
        for m, k in mapping.items():
            if scores[m] != prev["scores"][k]:
                raise ValueError("Different grading")
        rows.append(
            {
                "scores": scores,
                "raw": raw,
                "tags": prev["tags"],
                "target": prev["target"],
                "reason": data["panel_swaps"]["reason"],
            }
        )
        old.append(prev)
        print("replayed", i, flush=True)
    now = tables(rows, True)
    for name, table in former_tables(old, True).items():
        reverted = [
            {k: mapping[v] if k in ("method", "control") else v for k, v in r.items()}
            for r in now[name]
        ]
        if reverted != table:
            raise ValueError("Different tables")
    print("verified original pilots", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))

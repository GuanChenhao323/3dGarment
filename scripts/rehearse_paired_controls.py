"""Replay the first eight development controls and compare against their frozen outputs."""

import argparse
import tempfile
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from paired_controls import evaluate, freeze, project
from paired_endpoint import PLAN, cohort, dev, locked, preflight
from predict_stitch_program import digest, read


def run(study, fits, validation, refs):
    _, _, frozen = preflight(study, fits, validation)
    if digest(refs) != frozen["reference"]:
        raise ValueError("Validation references only")
    pred = validation / "first"
    dev.require_first(validation)
    full = locked(
        validation / "inputs.json", locked(validation / "plan.json", PLAN)["inputs"]
    )
    group = read(pred / "inputs.json")
    cohort(group, "val", 8)
    if group != {**full, "cases": full["cases"][:8]}:
        raise ValueError("Wrong pilot")
    source = study / "address_65cde9b2/canonical_fd036c34"
    projected = source / "inputs/generated"
    scored = source / "grade/generated"
    _, p = inputs(projected, "all", "project_stitch_addresses")
    _, s = inputs(scored, "all", "grade_stitch_addresses")
    config, lookup = freeze(study)
    with tempfile.TemporaryDirectory(dir=study, prefix="controls-replay-") as tmp:
        blind = Path(tmp) / "blind"
        out = Path(tmp) / "grade"
        texts, stamp = project(
            pred, group, read(pred / "grade/protocol.json"), config, lookup, blind
        )
        for i in range(1, 9):
            if (
                read(blind / f"case_{i:04d}.json")["drawings"]
                != checked(projected, p, i)["drawings"]
            ):
                raise ValueError("Projection drift")
        evaluate(pred, group, refs, blind, out, texts, stamp)
        for i in range(1, 9):
            got = read(out / f"case_{i:04d}.json")
            old = checked(scored, s, i)
            if got["results"] != old["results"] or got["proof"] != old["proof"]:
                raise ValueError("Score or correspondence drift")
        for name in ("scores.csv", "pairs.csv"):
            if digest(out / "all" / name) != digest(scored / "first" / name):
                raise ValueError("Summary drift")
    print("Eight paired designs, all controls and matching evidence reproduced")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "fits", "validation", "refs"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))

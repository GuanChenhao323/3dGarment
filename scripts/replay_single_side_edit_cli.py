"""Replay the saved-file editor and bound inactive-panel movement on the registered mesh cases."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_external_single_side_edits import unchanged
from test_paired_release_grading import same_panel
from test_published_single_gather_edits import atomic_table, metric
from test_subdivision_sleeve_edits import NAMES, morph
from test_versioned_native_programs import render

from sewable.core.pattern import load_garmentcode


def run(a):
    p = read(a.mesh / "protocol.json")
    rank = p["rank"]
    plan = a.cohort / "protocol.json"
    if p["cohort"] != digest(plan):
        raise ValueError("Wrong mesh cohort")
    gid = read(plan)["roster"][rank - 1]["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    cli = Path(__file__).with_name("apply_native_sleeve_edit.py")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "mesh": digest(a.mesh / "scores.csv"),
            "cli": digest(cli),
            "code": digest(Path(__file__)),
            "source": p["source"],
            "donor": p["donor"],
            "cases": "both commands, selected side, both sides with inactive donor guard, identity delta",
        },
    )
    expected = {
        (r["command"], r["panel"]): r
        for r in table(a.mesh / "scores.csv")
        if r["method"] == "arc_all" and r["requested"] == "0"
    }
    donor = render(gid, folder, single_side=True)
    rows = []
    with TemporaryDirectory(dir=a.out) as temp:
        tmp = Path(temp)
        dest = tmp / "edition.json"
        subprocess.run(
            [
                sys.executable,
                Path(__file__).with_name("test_external_single_side_edits.py"),
                "render",
                gid,
                folder,
                dest,
            ],
            env={
                **os.environ,
                "PYTHONPATH": str(a.overlay) + os.pathsep + os.environ["PYTHONPATH"],
            },
            check=True,
        )
        other = read(dest)
        if (donor["scipy"], other["scipy"]) != (p["donor"], p["source"]):
            raise ValueError("Wrong editions")
        source = other["exact_repair"]
        initial = load_garmentcode(source)

        def write(name, obj):
            path = tmp / name
            path.write_text(json.dumps(obj))
            return path

        src = write("source.json", source)
        before = write("before.json", donor["quantized_repair"])
        result = tmp / "edited.json"
        for side in ("left", "right"):
            changed = donor["quantized_" + side]
            target = other["exact_" + side]
            after = write("after.json", changed)
            args = (source, donor["quantized_repair"], changed, "arc")
            unscoped = load_garmentcode(morph(*args)[0])
            oracle = morph(*args, side=side)[0]
            inactive = [k for k in NAMES if not k.startswith(side + "_")]
            upper = 0.0
            for k in inactive:
                old, new = initial.panels[k], unscoped.panels[k]
                if not same_panel(old, new):
                    raise ValueError("Inactive panel topology differs")
                for e, f in zip(old.edges, new.edges, strict=True):
                    if e.kind == "arc":
                        raise ValueError(
                            "Bernstein bound inapplicable to a circular arc"
                        )
                    upper = max(
                        upper,
                        float(
                            np.linalg.norm(
                                np.asarray(e.pts) - np.asarray(f.pts), axis=1
                            ).max()
                        ),
                    )
            for label, scope, receive in (
                ("explicit", side, after),
                ("both", "both", after),
                ("identity", "both", before),
            ):
                subprocess.run(
                    [
                        sys.executable,
                        cli,
                        src,
                        before,
                        receive,
                        result,
                        "--side",
                        scope,
                    ],
                    check=True,
                )
                cut = read(result)
                intended = source if label == "identity" else target
                ref = source if label == "identity" else oracle
                grade = metric(cut, intended)
                match = json.dumps(cut, sort_keys=True) == json.dumps(
                    ref, sort_keys=True
                )
                _intact, untouched, stitches = unchanged(cut, source, side)
                rows.append(
                    {
                        "rank": rank,
                        "side": side,
                        "command": label,
                        "paper": grade["full"],
                        "sleeve_mm": grade["sleeve_mm"],
                        "reference_file_equal": int(match),
                        "untouched_exact": untouched,
                        "stitches_exact": stitches,
                        "unscoped_intact_upper_mm": upper,
                        "unscoped_same_intact_mesh_panels": sum(
                            int(expected[side, k]["same_source_mesh"]) for k in inactive
                        ),
                    }
                )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "mesh", "overlay", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())

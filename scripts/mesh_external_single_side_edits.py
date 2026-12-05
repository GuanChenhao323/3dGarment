"""Compare the intact sleeve's material triangulation after unilateral edits on a fixed design."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table, metric
from test_subdivision_sleeve_edits import morph
from test_versioned_native_programs import render


def signature(cut, root, scale):
    # Match panel enumeration across the unilateral experiment and isolated native mesher.
    doc = {
        **cut,
        "pattern": {**cut["pattern"], "panel_order": sorted(cut["pattern"]["panels"])},
    }
    with TemporaryDirectory(dir=root) as temp:
        path = Path(temp) / "spec.json"
        out = Path(temp) / "signatures.json"
        path.write_text(json.dumps(doc))
        subprocess.run(
            [
                sys.executable,
                Path(__file__).with_name("test_intact_sleeve_triangulation.py"),
                "worker",
                path,
                str(scale),
                out,
            ],
            env={**os.environ, "PYTHONHASHSEED": "0"},
            check=True,
        )
        return read(out)


def run(a):
    plan = a.cohort / "protocol.json"
    sweep = a.trial / "protocol.json"
    if read(sweep)["cohort"] != digest(plan):
        raise ValueError("Wrong unilateral experiment")
    item = read(plan)["roster"][a.rank - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Source changed")
    scale = simulation_settings(folder.parent / "dataset_properties_default_body.yaml")[
        "resolution_scale"
    ]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "sweep": digest(sweep),
            "cohort": digest(plan),
            "rank": a.rank,
            "source": "1.14.1",
            "donor": "1.15.3",
            "code": digest(Path(__file__)),
            "mesher": digest(
                Path(__file__).with_name("test_intact_sleeve_triangulation.py")
            ),
            "selection": "development: first split-topology case from registered edition bounds; prospective six: first by enrollment order",
            "scale": scale,
            "endpoint": "exact source, independent repeat, independently executed target, all-sleeve and requested-side transfer; order-invariant local material vertex and triangle signatures from fresh native processes",
        },
    )
    donor = render(gid, folder, single_side=True)
    with TemporaryDirectory(dir=a.out) as tmp:
        dest = Path(tmp) / "old.json"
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
        source = read(dest)
    if (donor["scipy"], source["scipy"]) != ("1.15.3", "1.14.1") or donor[
        "header"
    ] != source["header"]:
        raise ValueError("Changed editions")
    expected = {
        (r["side"], r["method"]): r
        for r in table(a.trial / f"r{a.rank:03d}.csv")
        if r["donor"] == donor["scipy"]
    }
    original = source["exact_repair"]
    base = signature(original, a.out, scale)
    if signature(original, a.out, scale) != base:
        raise ValueError("Native mesher repeat drift")
    rows = []
    for side in ("left", "right"):
        target = source["exact_" + side]
        args = (original, donor["quantized_repair"], donor["quantized_" + side], "arc")
        for name, cut in (
            ("target", target),
            ("arc_all", morph(*args)[0]),
            ("arc_scoped", morph(*args, side=side)[0]),
        ):
            sig = signature(cut, a.out, scale)
            if name == "target":
                goal = sig
            elif (
                abs(
                    metric(cut, target)["sleeve_mm"]
                    - float(expected[side, name]["sleeve_mm"])
                )
                > 1e-7
            ):
                raise ValueError("Changed paper result")
            for panel, values in sig.items():
                rows.append(
                    {
                        "rank": a.rank,
                        "command": side,
                        "method": name,
                        "panel": panel,
                        "requested": int(panel.startswith(side + "_")),
                        "same_source_mesh": int(values == base[panel]),
                        "same_target_mesh": int(values == goal[panel]),
                        "vertices": values[0],
                        "faces": values[1],
                        "source_faces": base[panel][1],
                        "target_faces": goal[panel][1],
                    }
                )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "trial", "overlay", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("rank", type=int)
    run(p.parse_args())

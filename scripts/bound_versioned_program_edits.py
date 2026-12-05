"""Certify when direct program editions require distinct messages on identical input."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from bound_pattern_contour_distance import edge_bounds
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_paired_release_grading import comparable
from test_published_single_gather_edits import atomic_table
from test_versioned_native_programs import render

from sewable.core.pattern import load_garmentcode


def run(a):
    plan = a.cohort / "protocol.json"
    if read(a.previous / "protocol.json")["roster"] != digest(plan):
        raise ValueError("Mismatched direct-edition trial")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(plan),
            "previous": digest(a.previous / "scores.csv"),
            "code": digest(Path(__file__)),
            "separation": "distinct required native topology or matched-edge Hausdorff lower bound above 6 mm; identical two amplitude bytes and either common received cut",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        gid = item["gid"]
        folder = a.data.joinpath(*gid.split("__"))
        first = render(gid, folder)
        with TemporaryDirectory(dir=a.out) as temp:
            out = Path(temp) / "donor.json"
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("test_versioned_native_programs.py")),
                    "render",
                    gid,
                    str(folder),
                    str(out),
                ],
                env=dict(
                    os.environ,
                    PYTHONPATH=str(a.overlay) + os.pathsep + os.environ["PYTHONPATH"],
                ),
                check=True,
            )
            second = read(out)
        if (first["scipy"], second["scipy"]) != ("1.15.3", "1.14.1") or first[
            "header"
        ] != second["header"]:
            raise ValueError("Changed common prefix or program")
        for stage in ("repair", "edit"):
            x, y = [load_garmentcode(v["exact_" + stage]) for v in (first, second)]
            same = comparable(x, y)
            lo = hi = 0.0
            witness = ""
            if same:
                for name in sorted(x.panels):
                    for i, (e, f) in enumerate(
                        zip(x.panels[name].edges, y.panels[name].edges, strict=True)
                    ):
                        lower, upper = edge_bounds(e, f, 0.025, lo)
                        if lower > lo:
                            lo, witness = lower, f"{name}/{i}"
                        hi = max(hi, upper)
            rows.append(
                {
                    "rank": rank,
                    "stage": stage,
                    "same_topology": int(same),
                    "lower_mm": lo if same else None,
                    "upper_mm": hi if same else None,
                    "witness": witness,
                    "incompatible": int(not same or lo > 6),
                }
            )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "previous", "overlay", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())

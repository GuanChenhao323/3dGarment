"""Follow the seven frozen model/geometry disagreements through cold-start cloth simulation."""

import argparse
import csv
import json
from pathlib import Path

from drape_staged_cuff_edits import compare_drapes
from prepare_recovered_drapes import record_json
from test_frozen_seam_memory import sha

METHODS = ("two_predicted", "eight_measured")
FIELDS = (
    "rank",
    "arm",
    "reference",
    "side",
    "half",
    "seam",
    "curve_mm",
    "surface_mm",
    "static",
    "body_contacts",
    "self_contacts",
    "failure",
    "repair_state",
)


def run(a):
    a.idle_card = True
    frozen = (
        Path(__file__).resolve().parents[1] / "reports/cuff_eight_assembly_trace.csv"
    )
    with frozen.open() as f:
        refs = {
            int(r["position"]): r
            for r in csv.DictReader(f)
            if r["metric"] == "exported_width_error_mm" and float(r["change"]) == 0.9
        }
    selected = json.loads((a.export / "selection.json").read_bytes())
    if len(refs) != 7 or sorted(selected) != sorted(
        [i, r["side"], r["repair_state"]] for i, r in refs.items()
    ):
        raise ValueError("Changed frozen disagreement cohort")
    ids = json.loads((a.root / "pert/batch_protocol.json").read_bytes())["ids"]
    with (a.export / "curves.csv").open() as f:
        exported = {(int(r["position"]), r["method"]): r for r in csv.DictReader(f)}
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": sha(frozen),
            "assembly": sha(a.export / "curves.csv"),
            "ranks": sorted(refs),
            "grade": 0.9,
            "script": sha(Path(__file__)),
            "draping": sha(Path(__file__).with_name("drape_staged_cuff_edits.py")),
        },
    )
    for i, r in sorted(refs.items()):
        batch, avatar, sid = ids[i - 1].split(":")[0].split("__")
        if avatar != "default_body":
            raise ValueError("Expected native default body")
        a.config = a.data / batch / avatar / ("dataset_properties_" + avatar + ".yaml")
        specs = {}
        for arm in ("repeat", *METHODS):
            row = exported[i, arm]
            if (
                row["side"] != r["side"]
                or row["repair_state"] != r["repair_state"]
                or row["failure"]
                or abs(float(row["exported_width_error_mm"]) - float(r[arm])) > 1e-6
            ):
                raise ValueError("Exported width or arm no longer matches frozen case")
            specs[arm] = json.loads(
                (
                    a.export / "specs" / str(i) / arm / (sid + "_specification.json")
                ).read_bytes()
            )
        folder = a.out / str(i)
        folder.mkdir(exist_ok=True)
        dest = folder / "selected.csv"
        if not dest.exists():
            rows = [
                {**x, "repair_state": r["repair_state"]}
                for x in compare_drapes(a, folder, i, sid, specs, METHODS)
                if x.get("side", r["side"]) == r["side"]
            ]
            if not rows:
                raise ValueError("No score or failure for this wrist")
            write_rows(dest, rows)
        with dest.open() as f:
            yield from csv.DictReader(f)


def write_rows(path, rows):
    work = path.with_suffix(".partial")
    try:
        with work.open("w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)
        work.replace(path)
    finally:
        work.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "export", "data", "system_dir", "texture", "out"):
        parser.add_argument(n, type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    write_rows(a.out / "summary.csv", list(run(a)))

"""Test whether the weak-gather exporter retained a point setting in its ease bound."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from resolve_plain_sleeve_reach import table
from test_sewn_hem_reference import HOLDOUT
from test_transverse_sleeve_tape import released_task


def run(a):
    rows = table(a.study / (a.source + ".csv"))
    proto = read(a.study / "protocol.json")
    results = []
    views = (
        ("archived",) if a.source == "teacher" else ("archived", "redraft", "received")
    )
    if len(proto["cases"]) != 43:
        raise ValueError("Expected the fixed 43-design natural cohort")
    for key, rec in proto["cases"].items():
        gid, block, rank = (rec[k] for k in ("gid", "block", "rank"))
        folder = a.dataset.joinpath(*gid.split("__"))
        params = yaml.safe_load(
            (folder / (folder.name + "_design_params.yaml")).read_text()
        )["design"]
        truth = float(params["sleeve"]["connect_ruffle"]["v"])
        with TemporaryDirectory(dir=a.study) as tmp:
            _, _, grade = released_task(
                gid, folder, truth, Path(tmp), program_bounds=True
            )
            for view in views:
                history = [
                    r
                    for r in rows
                    if r["block"] == block
                    and int(r["rank"]) == rank
                    and r["view"] == view
                    and r["source"] == a.source
                ]
                (control,) = (r for r in history if r["method"] == "width_constrained")
                if float(control["truth"]) != truth:
                    raise ValueError("Changed source factor")
                if (
                    (control["front_op"], control["back_op"]) != ("ease", "ease")
                    or not control["lo"]
                    or not control["hi"]
                ):
                    continue
                lo, hi = float(control["lo"]), float(control["hi"])
                if not 1.0 <= lo <= hi <= 1.2:
                    raise ValueError("Unexpected effective bounds")
                projected = float(control["choice"]) if control["choice"] else None
                for rule, value in (
                    ("lower", lo),
                    ("middle", (hi + lo) / 2),
                    ("upper", hi),
                    ("projected", projected),
                ):
                    rep, edit = grade(value)
                    if rule == "projected" and (rep, edit) != (
                        int(control["repair"]),
                        int(control["edit"]),
                    ):
                        raise ValueError(
                            "Changing the decoder changed the archived control"
                        )
                    results.append(
                        dict(
                            block=block,
                            rank=rank,
                            split="previous_holdout"
                            if block in HOLDOUT
                            else "original",
                            view=view,
                            source=a.source,
                            rule=rule,
                            truth=truth,
                            choice=value,
                            absolute_error=abs(value - truth)
                            if value is not None
                            else None,
                            repair=rep,
                            edit=edit,
                            joint=rep * edit,
                        )
                    )
    if a.source == "teacher" and len(results) != 23 * 4:
        raise ValueError("Missing mapped weak-gather supervision")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(
            f,
            [
                "block",
                "rank",
                "split",
                "view",
                "source",
                "rule",
                "truth",
                "choice",
                "absolute_error",
                "repair",
                "edit",
                "joint",
            ],
        )
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--source", required=True, choices=("teacher", "model"))
    run(p.parse_args())

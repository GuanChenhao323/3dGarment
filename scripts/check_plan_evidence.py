"""Rebuild development contrasts from sealed per-design scores without writing data."""

import argparse
import csv
import io
from pathlib import Path

import grade_curve_assignment as curves
import grade_gather_attribution as gather
import grade_relative_outlines as initial
import verify_relative_outlines as projected
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import STRATA
from grade_stitch_vertex import sealed
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest

STAGES = {
    "initial": ("grade_outlines", "outlines", initial),
    "gather": ("gather_grade", "gather_attribution", gather),
    "projected": ("verify_outlines", "verified_outlines", projected),
}


def render(records):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    return f.getvalue().encode("ascii")


def check_design(scores):
    for z in scores.values():
        if not (
            z["exact_joint"]
            <= z["joint"]
            <= z["verified_rule"]
            <= z["full_rule"]
            <= z["full_side"]
            <= z["full_kind"]
            <= z["complete"]
            <= z["valid"]
            and z["verified_rule"] == z["verified"] * z["full_rule"]
            and z["joint"] == z["verified_rule"] * z["self_pass"]
            and z["exact_joint"] == z["joint"] * z["exact"]
            and sum(
                z[k]
                for k in ("bad_kind", "bad_side", "bad_amount", "bad_self", "joint")
            )
            == z["verified"]
            and z["hits"] <= z["matched"] <= z["seams"]
        ):
            raise ValueError("Inconsistent rule or verification counts")
    for field in ("incidence", "oriented", "exact", "seams", "gathers", "other"):
        if len({z[field] for z in scores.values()}) != 1:
            raise ValueError(f"Unequal support for {field}")


def run(root, stage, first, published):
    private(root)
    folder, prefix, grader = (
        ("curve_grade", "curve_assignment", curves)
        if stage == "curves"
        else STAGES[stage]
    )
    out = root / folder
    part = "first" if first else "all"
    meta, files = inputs(out, part, grader.__name__)
    for k, v in meta["modules"].items():
        if digest(Path("sewable", k + ".py")) != v:
            raise ValueError("Module drift")
    if grader is initial:
        sources = ("draw_outlines", "draw", "garments")
        versions = {"draw_outlines": meta["draw"], "garments": meta["base"]}
    else:
        sources = gather.ARCHIVES if grader is gather else grader.SOURCES
        versions = meta["sources"]
        if set(sources) != set(versions):
            raise ValueError("Missing upstream manifest")
    upstream = {k: sealed(root / k, "all") for k in sources}
    for k, v in versions.items():
        if digest(root / k / "all/done.json") != v:
            raise ValueError(f"Stale source {k}")
    pilot = sealed(out, "first")
    rows = []
    expected = set()
    for i in PILOT if first else range(1, 501):
        key = f"case_{i:03d}.json"
        expected.add(key)
        r = checked(out, files, i)
        sig = {k: upstream[k][key] for k in sources}
        if r["input"] != (list(sig.values()) if grader is initial else sig):
            raise ValueError(f"Wrong upstream row {i}")
        if i in PILOT and files[key] != pilot[key]:
            raise ValueError(f"Pilot mismatch {i}")
        if grader is not initial:
            check_design(r["scores"])
        if grader is curves:
            for arm in curves.ARMS:
                a, z = r["raw"][arm], r["scores"][arm]
                if z["valid"] and (
                    a["complete"] != z["complete"]
                    or a["matched"] != z["matched"]
                    or a["over"] - z["fixed"] + z["harmed"] != z["over"]
                ):
                    raise ValueError("Seam transition mismatch")
            if (
                r["scores"]["free"]
                != checked(root / "verify_outlines", upstream["verify_outlines"], i)[
                    "scores"
                ]["free"]
            ):
                raise ValueError("Changed baseline")
        rows.append(r)
    if not first:
        if any(sum(k in r["tags"] for r in rows) != n for k, n in STRATA.items()):
            raise ValueError("Wrong evaluation population")
        if grader is not initial and len({r["target"] for r in rows}) != 325:
            raise ValueError("Changed graph grouping")
    tables = initial.tables(rows) if grader is initial else grader.tables(rows, first)
    for f, table in tables.items():
        expected.add(part + "/" + f)
        raw = render(table)
        if raw != (out / part / f).read_bytes():
            raise ValueError(f"Cannot reproduce {stage} {f}")
        if published and raw != Path("reports", prefix + "_" + f).read_bytes():
            raise ValueError(f"Published table differs for {stage} {f}")
    if set(files) != expected:
        raise ValueError("Missing or unexpected artifacts")
    print(stage, len(rows), "designs,", len(tables), "tables verified", flush=True)
    return (meta["paired"], meta["refs"], [(r["rank"], r["tags"]) for r in rows])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=(*STAGES, "all", "curves"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    args = p.parse_args()
    cohort = None
    for name in STAGES if args.stage == "all" else [args.stage]:
        current = run(args.root, name, args.first, args.published)
        if cohort is not None and current != cohort:
            raise ValueError("Changed cohort or support across stages")
        cohort = current

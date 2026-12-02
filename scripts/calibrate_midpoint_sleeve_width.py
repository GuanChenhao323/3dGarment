"""Test whether simulating one extra executable sleeve resolves the interior width response."""

import argparse
import csv
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import registered_spec
from localize_sleeve_damage import digest
from measure_front_edit_disagreement import file_functions
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from test_fullness_reference_spacing import invert
from test_released_sleeve_area import mesh_from
from test_transverse_sleeve_histories import contour_grader, quarter_mark


def midpoint_widths(a, gid, folder, spec):
    sid = gid.split("__")[-1]
    cut = folder / (sid + "_specification.json")
    registered_spec(cut, spec)
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        model = mesh_from(cut, Path(tmp) / "mesh", sid, a.resolution)
        pat = load_garmentcode(read(cut))
        values = []
        for i in (0, 1):
            meta = read(folder / str(i) / "result.json")
            if meta["protocol"] != dict(
                cut=digest(cut),
                solver=digest(a.config),
                texture=digest(a.texture),
                repeat=i,
            ):
                raise ValueError("Changed midpoint solver configuration or cut")
            if meta.get("failure"):
                values.append(None)
                continue
            path = Path(meta["drape"]["final_mesh"])
            if path.name != sid + "_sim.obj" or not path.resolve().is_relative_to(
                (folder / str(i)).resolve()
            ):
                raise ValueError("Unexpected executable midpoint surface")
            values.append(quarter_mark(model, pat, path, sid, True)["geo_surface"])
    return values


def design(a, gid, folder, rows):
    if {(float(r["ratio"]), int(r["repeat"])) for r in rows} != {
        (t, i) for t in (1.05, 1.1, 1.15) for i in (0, 1)
    } or len(rows) != 6:
        raise ValueError("Missing intermediate target measurements")
    outputs, _ = file_functions(a, gid)
    grade = contour_grader(outputs, gid, a.dataset.joinpath(*gid.split("__")))
    widths = midpoint_widths(a, gid, folder, outputs(1.1)[0])
    middle = None if None in widths else mean(widths)
    for r in rows:
        truth = float(r["ratio"])
        lo, hi, obs = [float(r[k]) for k in ("low_mm", "high_mm", "measurement_mm")]
        if not lo < hi:
            raise ValueError("Expected an increasing two-endpoint response")
        base = invert(obs, [lo, hi], [1.0, 1.2])
        if abs(base - float(r["choice"])) > 1e-9 or grade(base, truth) != (
            int(r["repair"]),
            int(r["edit"]),
        ):
            raise ValueError("Two-endpoint CAD comparison did not reproduce")
        pred = (
            None if middle is None else invert(obs, [lo, middle, hi], [1.0, 1.1, 1.2])
        )
        rep, edit = grade(pred, truth)
        yield dict(
            rank=r["rank"],
            truth=truth,
            repeat=r["repeat"],
            reading_mm=obs,
            low_mm=lo,
            high_mm=hi,
            midpoint0_mm=widths[0],
            midpoint1_mm=widths[1],
            baseline=base,
            choice=pred,
            baseline_joint=r["joint"],
            repair=rep,
            edit=edit,
            joint=rep * edit,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "config", "texture", "reports", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.references = a.root / "references"
    a.resolution = yaml.safe_load(a.config.read_text())["sim"]["config"][
        "resolution_scale"
    ]
    rows = []
    used = set()
    for group, field, mid in (
        ("original", "field_interior_replay", "executable_fullness_reference_native"),
        (
            "replication",
            "midpoint_replication/fields",
            "midpoint_replication/executable",
        ),
    ):
        a.fields = a.root / field
        cfg = read(a.fields / "protocol.json")
        lib = a.root / mid
        stamp = read(lib / "protocol.json")
        roster = cfg["cases"]
        if (
            roster != stamp["roster"]
            or len(set(roster)) != 4
            or used.intersection(roster)
            or any(
                cfg[k] != stamp[k] or stamp[k] != digest(path)
                for k, path in (("config", a.config), ("texture", a.texture))
            )
        ):
            raise ValueError("Changed calibration cohort")
        used.update(roster)
        previous = table(a.reports / ("cap_interior_width_" + group + ".csv"))
        for rank, gid in enumerate(roster, 1):
            control = [
                r
                for r in previous
                if r["method"] == "transport_width" and int(r["rank"]) == rank
            ]
            rows.extend(
                dict(cohort=group, **r)
                for r in design(a, gid, lib / gid.split("__")[-1], control)
            )
    if len(rows) != 48:
        raise ValueError("Incomplete midpoint comparison")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)

"""Evaluate rounded sleeve evidence at two newly measured, between-calibration settings."""

import argparse
import csv
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
import yaml

from certify_sleeve_width_rounding import rounded
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import registered_spec, native_spec
from localize_sleeve_damage import digest
from measure_front_edit_disagreement import file_functions
from probe_program_cap_ambiguity import canonical
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from sleeve_candidate_width import candidate_geodesics
from test_fullness_reference_spacing import invert
from test_released_sleeve_area import mesh_from
from test_transverse_sleeve_histories import contour_grader, draped_marks
from transfer_sleeve_witnesses import cap_edges


def garment(a, rank, gid, calibration, old):
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    output, _ = file_functions(a, gid)
    grade = contour_grader(output, gid, folder)
    low, mid, high = (
        float(calibration["low_mm"]),
        mean(float(calibration[k]) for k in ("midpoint0_mm", "midpoint1_mm")),
        float(calibration["high_mm"]),
    )
    for truth in (1.05, 1.075, 1.1, 1.125, 1.15):
        new = truth in (1.075, 1.125)
        base = (
            a.archive / sid / f"{truth:.3f}"
            if new
            else a.fields / "targets" / sid / f"{truth:.2f}"
        )
        cut = base / (sid + "_specification.json")
        native = registered_spec(cut, native_spec(gid, folder, truth))
        pat = load_garmentcode(native)
        caps = cap_edges(canonical(pat))
        if len(caps) != 4:
            raise ValueError("Missing material seams")
        lengths = {
            f"{side}_{half}_mm": pat.edge(k).length()
            for (side, half), (k, _) in caps.items()
        }
        after = load_garmentcode(native_spec(gid, folder, 1.1 * truth))
        if cap_edges(canonical(after)) != caps:
            raise ValueError("Continuation changes registered cap addresses")
        lengths.update(
            {
                f"edit_{side}_{half}_mm": after.edge(k).length()
                for (side, half), (k, _) in caps.items()
            }
        )
        with TemporaryDirectory(dir=a.output.parent) as tmp:
            if a.flat:
                w = candidate_geodesics(
                    cut, Path(tmp) / "mesh", sid, a.res, (0.25, 0.5)
                )
                q, h = w[0.25], w[0.5]
                yield dict(
                    rank=rank,
                    truth=truth,
                    between=int(new),
                    quarter_mm=q,
                    half_mm=h,
                    quarter5_mm=None if q is None else rounded(q, 5),
                    half5_mm=None if h is None else rounded(h, 5),
                    **lengths,
                )
                continue
            mesh = mesh_from(cut, Path(tmp) / "mesh", sid, a.res)
            for j in (0, 1):
                res = read(base / str(j) / "result.json")
                stamp = dict(
                    config=digest(a.config), texture=digest(a.texture), repeat=j
                )
                if new:
                    stamp["cut"] = digest(cut)
                else:
                    stamp.update(spec=digest(cut), ratio=truth, id=gid)
                if res["protocol"] != stamp:
                    raise ValueError("Different drape protocol")
                widths = [None, None]
                if not res.get("failure"):
                    path = Path(res["drape"]["final_mesh"])
                    if (
                        not path.resolve().is_relative_to((base / str(j)).resolve())
                        or path.name != sid + "_sim.obj"
                    ):
                        raise ValueError("Wrong outgoing surface")
                    marks = draped_marks(mesh, pat, path, sid, (0.25, 0.5), True)
                    widths = [marks[f]["geo_surface"] for f in (0.25, 0.5)]
                q, h = widths
                if not new and (
                    q is None or abs(q - float(old[(truth, j)]["width_raw_mm"])) > 1e-6
                ):
                    raise ValueError("Archived quarter measurement changed")
                rq, rh = [None if v is None else rounded(v, 5) for v in widths]
                row = dict(
                    rank=rank,
                    truth=truth,
                    repeat=j,
                    between=int(new),
                    quarter_mm=q,
                    half_mm=h,
                    quarter5_mm=rq,
                    half5_mm=rh,
                    static=res.get("drape", {}).get("static"),
                    failure=res.get("failure", ""),
                    **lengths,
                )
                for name, knot, rat in (
                    ("ends", [low, high], [1.0, 1.2]),
                    ("midpoint", [low, mid, high], [1.0, 1.1, 1.2]),
                ):
                    t = None if rq is None else invert(rq, knot, rat)
                    rep, edit = grade(t, truth)
                    row.update(
                        {
                            name + "_choice": t,
                            name + "_repair": rep,
                            name + "_edit": edit,
                            name + "_joint": rep * edit,
                        }
                    )
                yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "root",
        "dataset",
        "config",
        "texture",
        "archive",
        "reports",
        "output",
    ):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--flat", action="store_true", help="Measure one pristine flat cut per history"
    )
    a = p.parse_args()
    a.references = a.root / "references"
    a.fields = a.root / "midpoint_replication/fields"
    cfg = read(a.archive / "protocol.json")
    roster = read(a.fields / "protocol.json")["cases"][:2]
    if (
        cfg["cases"] != roster
        or cfg["ratios"] != [1.075, 1.125]
        or cfg["starts"] != 2
        or cfg["configuration"] != digest(a.config)
        or cfg["texture"] != digest(a.texture)
    ):
        raise ValueError("Changed between-calibration roster or physics")
    a.res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    mid = table(a.reports / "cap_midpoint_width.csv")
    raw = table(a.reports / "cap_interior_width_replication.csv")
    rows = []
    for i, gid in enumerate(roster, 1):
        calib = next(
            r for r in mid if r["cohort"] == "replication" and int(r["rank"]) == i
        )
        old = {
            (float(r["ratio"]), int(r["repeat"])): r
            for r in raw
            if r["method"] == "flat_width" and int(r["rank"]) == i
        }
        rows.extend(garment(a, i, gid, calib, old))
    if len(rows) != (10 if a.flat else 20):
        raise ValueError("Incomplete paired target observations")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)

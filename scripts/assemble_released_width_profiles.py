"""Follow continuous sleeve decisions into four material-verified sewn curves before dynamics."""

import argparse
import csv
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from assemble_marked_sleeve_caps import build
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from measure_front_edit_disagreement import file_functions
from resolve_plain_sleeve_reach import table
from score_released_routed_seams import curve_distance, release_curves


def garment(a, gid, rank, rows, work):
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    res = yaml.safe_load(
        (folder.parent / "dataset_properties_default_body.yaml").read_text()
    )["sim"]["config"]["resolution_scale"]
    source = read(folder / (sid + "_specification.json"))
    targets = {}
    for task, spec in (
        ("repair", source),
        ("edit", native_spec(gid, folder, None, multiplier=1.1)),
    ):
        _, ids, curves = build(spec, work, sid, res)
        if len(ids) != 4:
            raise ValueError("Target sleeve topology changed")
        targets[task] = curves
        if task == "repair":
            confirmed, miss = release_curves(
                folder, sid, {ids[k]: v for k, v in curves.items()}
            )
            verified = {k: ids[k] in confirmed for k in ids}
            reasons = {
                k: miss.get(ids[k], "absent_curve" if k not in curves else "")
                for k in ids
            }
            names = tuple(sorted(ids))
        elif set(ids) != set(names):
            raise ValueError("Author changed cap labels")
    outputs, _ = file_functions(a, gid)

    @lru_cache(None)
    def assembled(choice):
        return [build(spec, work, sid, res)[2] for spec in outputs(choice)]

    for row in rows:
        v = float(row["choice"]) if row["choice"] else None
        lines = assembled(v) if v is not None else ({}, {})
        for task, mapped in zip(("repair", "edit"), lines, strict=True):
            for name in names:
                ok = (
                    (task == "edit" or verified[name])
                    and name in targets[task]
                    and name in mapped
                )
                yield dict(
                    cohort=a.cohort,
                    rank=rank,
                    truth=row["truth"],
                    method=row["method"],
                    sample=row["sample"],
                    choice=v,
                    task=task,
                    panel=name,
                    source_verified=int(verified[name]),
                    cad_pass=row[task],
                    material_error_mm=curve_distance(mapped[name], targets[task][name])
                    if ok
                    else None,
                    missing=""
                    if ok
                    else reasons[name] or "missing_candidate_or_target",
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "grades", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--cohort", required=True, choices=("original", "replication"))
    a = p.parse_args()
    a.references = a.root / "references"
    a.fields = a.root / (
        "field_interior_replay"
        if a.cohort == "original"
        else "midpoint_replication/fields"
    )
    reg = read(a.fields / "protocol.json")
    decisions = [
        r
        for r in table(a.grades)
        if r["cohort"] == a.cohort
        and r["method"]
        in ("keep", "wide_flat", "wide_linear", "stem_direct", "supplied")
    ]
    rows = []
    for rank, gid in enumerate(reg["cases"], 1):
        part = [r for r in decisions if int(r["rank"]) == rank]
        if len(part) != 6:
            raise ValueError("Incomplete action roster")
        with TemporaryDirectory(dir=a.output.parent) as td:
            rows.extend(garment(a, gid, rank, part, Path(td)))
    if len(rows) != 192:
        raise ValueError("Incomplete four-seam assembly test")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)

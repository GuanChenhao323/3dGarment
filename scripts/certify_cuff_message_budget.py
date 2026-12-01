"""Certify a three-bit lower bound using nine legal authors with a common damaged cut."""

import argparse
import csv
import json
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from assets.bodies.body_params import BodyParameters
from cuff_interval_record import archive, grade, radius
from certify_cuff_width_alias import GRADE, with_fullness
from edit_repaired_cuff_fullness import redraft_spec
from test_cuff_wrist_memory import dimensions

SEPARATION_MM = 6.1


def witness(rid, dataset, tmp, separation=SEPARATION_MM):
    parts = rid.split(":")[0].split("__")
    sid = parts[-1]
    folder = dataset.joinpath(*parts)
    cfg = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_bytes())[
        "design"
    ]
    body = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
    wrist = 10 * body["wrist"]
    if cfg["left"]["enable_asym"]["v"]:
        return {"status": "asymmetric"}
    length, _ = dimensions(redraft_spec(sid, body, cfg, 1))
    nominal = [GRADE * (wrist + j * separation) for j in range(9)]
    lo, hi = cfg["sleeve"]["cuff"]["top_ruffle"]["range"]
    midpoint = (wrist + nominal[-1]) / 2
    if not all(lo <= length * c / v <= hi for v in nominal for c in (1, GRADE)):
        return {"status": "outside_native_range"}
    if not lo <= length / midpoint <= hi:
        return {"status": "midpoint_outside_native_range"}
    targets, displacements = [], []
    boundary_errors = []
    first = None
    for j, x in enumerate(nominal):
        author = with_fullness(cfg, length / x)
        before = dimensions(redraft_spec(sid, body, author, 1))[1]
        goal = dimensions(redraft_spec(sid, body, author, GRADE))[1]
        if (
            abs(before - max(wrist, x)) > 1e-5
            or abs(goal - (wrist + j * separation)) > 1e-5
        ):
            return {"status": "target_not_realized"}
        if separation != SEPARATION_MM:
            ratio = author["sleeve"]["cuff"]["top_ruffle"]["v"]
            message = archive(
                rid,
                wrist,
                redraft_spec(sid, body, author, 1),
                probe_allowed=lo <= 0.9 * ratio <= hi,
                calibrate=lambda author=author: redraft_spec(sid, body, author, 0.9),
            )
            for sign in (-1, 1):
                observed = before + sign * (radius(wrist) - 1e-6)
                boundary_errors.append(
                    abs(grade(message, rid, wrist, GRADE, observed) - goal)
                )
        damage = with_fullness(author, length / midpoint)
        spec = redraft_spec(sid, body, damage, 1)
        spec["pattern"]["stitches"].sort(key=lambda s: json.dumps(s, sort_keys=True))
        path = tmp / "receipt.json"
        path.write_text(
            json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
        )
        receipt = path.read_bytes()
        path.unlink()
        width = dimensions(json.loads(receipt))[1]
        if abs(width - midpoint) > 1e-5:
            return {"status": "substitution_not_realized"}
        if first is not None and receipt != first:
            return {"status": "different_canonical_receipt"}
        first = receipt
        targets.append(goal)
        displacements.append(abs(width - before))
    gap = min(b - a for a, b in pairwise(targets))
    return {
        "status": "witness" if gap > 6 else "gap_too_small",
        "authors": len(targets),
        "minimum_target_gap_mm": gap,
        "max_input_change_mm": max(displacements),
        "error_lower_bound_mm": gap / 2,
        **(
            {
                "inside_radius_checks": len(boundary_errors),
                "inside_radius_max_error_mm": max(boundary_errors),
            }
            if boundary_errors
            else {}
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "roster", "data", "out"):
        p.add_argument(n, type=Path)
    p.add_argument(
        "--near-boundary",
        action="store_true",
        help="Recheck registered position seven at 6.0001 mm spacing",
    )
    a = p.parse_args()
    ids = json.loads((a.root / "clean/batch_protocol.json").read_bytes())["ids"]
    with a.roster.open() as f:
        ranks = [int(r["position"]) for r in csv.DictReader(f) if r["included"] == "1"]
    if len(ranks) != 52 or len(set(ranks)) != 52 or len(ids) != 500:
        raise ValueError("Unexpected cuff cohort")
    if a.near_boundary:
        if 7 not in ranks:
            raise ValueError("Missing preregistered boundary design")
        ranks = [7]
    with a.out.open("x", newline="") as f:
        writer = csv.DictWriter(
            f,
            (
                "position",
                "status",
                "authors",
                "minimum_target_gap_mm",
                "max_input_change_mm",
                "error_lower_bound_mm",
            )
            + (
                ("inside_radius_checks", "inside_radius_max_error_mm")
                if a.near_boundary
                else ()
            ),
        )
        writer.writeheader()
        for rank in ranks:
            with TemporaryDirectory(dir=a.out.parent) as tmp:
                writer.writerow(
                    {
                        "position": rank,
                        **witness(
                            ids[rank - 1],
                            a.data,
                            Path(tmp),
                            6.0001 if a.near_boundary else SEPARATION_MM,
                        ),
                    }
                )
            f.flush()

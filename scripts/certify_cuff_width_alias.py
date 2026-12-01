"""Construct two legal author histories that collide after a bilateral fullness substitution."""

import argparse
import csv
import json
import math
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from assets.bodies.body_params import BodyParameters
from cuff_receipt_response import (
    WIDTH_STEP_MM,
    latent_record,
    packet,
    read_width,
    width_only_record,
)
from edit_repaired_cuff_fullness import joints, redraft_spec
from grade_after_bilateral_repair import band_edge_estimate
from test_cuff_wrist_memory import dimensions
from test_hidden_sleeve_length import solver_hash

from sewable.core.pattern import load_garmentcode

GRADE = 0.925


def with_fullness(design, value):
    d = deepcopy(design)
    d["sleeve"]["cuff"]["top_ruffle"]["v"] = value
    return d


def case(rid, dataset, tmp, latent=False):
    parts = rid.split(":")[0].split("__")
    path = dataset.joinpath(*parts)
    sid = parts[-1]
    d = yaml.safe_load((path / (sid + "_design_params.yaml")).read_bytes())["design"]
    body = BodyParameters(str(path / (sid + "_body_measurements.yaml")))
    wrist = body["wrist"] * 10
    if d["left"]["enable_asym"]["v"]:
        return {"status": "asymmetric"}
    length, original = dimensions(redraft_spec(sid, body, d, 1.0))
    rmin, rmax = d["sleeve"]["cuff"]["top_ruffle"]["range"]
    step = WIDTH_STEP_MM
    first = math.ceil(max(wrist + 1e-5, length / rmax) / step)
    last = math.floor(length * GRADE / (step * rmin)) - 4
    if first > last:
        return {"status": "insufficient_legal_width_range"}
    z = min(range(first, last + 1), key=lambda n: abs((n + 2) * step - original))
    midpoint = (z + 2) * step
    rows = []
    for i, n in enumerate((z, z + 4)):
        requested = n * step
        author = with_fullness(d, length / requested)
        src = redraft_spec(sid, body, author, 1.0)
        _, width = dimensions(src)
        if abs(width - requested) > 1e-5 or width <= wrist + 1e-5:
            return {"status": "authored_width_not_realized"}
        factor = author["sleeve"]["cuff"]["top_ruffle"]["v"]
        both = packet(
            rid,
            wrist,
            src,
            probe_allowed=rmin <= 0.9 * factor <= rmax,
            bits=2,
            use_residue=True,
            calibrate=lambda author=author: redraft_spec(sid, body, author, 0.9),
        )
        pure = width_only_record(rid, wrist, src)
        if latent:
            shared = latent_record(
                rid,
                wrist,
                src,
                probe_allowed=rmin <= 0.9 * factor <= rmax,
                calibrate=lambda author=author: redraft_spec(sid, body, author, 0.9),
            )
        damaged = with_fullness(author, length / midpoint)
        spec = redraft_spec(sid, body, damaged, 1.0)
        file = tmp / f"receipt-{i}.json"
        file.write_text(
            json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
        )
        receipt = file.read_bytes()
        file.unlink()
        cut = load_garmentcode(json.loads(receipt))
        obs = band_edge_estimate(cut, [joints(cut, s) for s in ("left", "right")])
        if not math.isclose(obs, midpoint, abs_tol=1e-5, rel_tol=0):
            return {"status": "substitution_width_not_realized"}
        target = dimensions(redraft_spec(sid, body, author, GRADE))[1]
        rows.append(
            (
                receipt,
                both,
                pure,
                width,
                obs,
                target,
                read_width(both, rid, wrist, GRADE, obs),
                read_width(pure, rid, wrist, GRADE, obs),
                read_width(shared, rid, wrist, GRADE, obs) if latent else None,
            )
        )
    a, b = rows
    same_bytes = a[0] == b[0]
    same_canonical = solver_hash(json.loads(a[0])) == solver_hash(json.loads(b[0]))
    if not same_canonical or a[1] != b[1] or a[6] != b[6] or a[2] == b[2]:
        return {"status": "file_or_symbol_condition_failed"}
    gap = abs(a[5] - b[5])
    return {
        "status": "witness" if gap > 6 else "targets_within_6mm",
        "receipt_bytes_equal": int(same_bytes),
        "canonical_receipt_equal": int(same_canonical),
        "dual_bytes_equal": 1,
        "pure_bytes_equal": 0,
        "max_input_change_mm": max(abs(x[3] - x[4]) for x in rows),
        "edited_gap_mm": gap,
        "common_output_bound_mm": gap / 2,
        "dual_max_error_mm": max(abs(x[6] - x[5]) for x in rows),
        "pure_max_error_mm": max(abs(x[7] - x[5]) for x in rows),
        **(
            {"latent_max_error_mm": max(abs(x[8] - x[5]) for x in rows)}
            if latent
            else {}
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "roster", "data", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--latent", action="store_true")
    a = p.parse_args()
    ids = json.loads((a.root / "clean/batch_protocol.json").read_bytes())["ids"]
    with a.roster.open() as f:
        selected = [
            int(r["position"]) for r in csv.DictReader(f) if r["included"] == "1"
        ]
    if len(set(selected)) != 52 or len(selected) != 52 or len(ids) != 500:
        raise ValueError("Unexpected frozen cuff cohort")
    fields = (
        "position",
        "status",
        "receipt_bytes_equal",
        "canonical_receipt_equal",
        "dual_bytes_equal",
        "pure_bytes_equal",
        "max_input_change_mm",
        "edited_gap_mm",
        "common_output_bound_mm",
        "dual_max_error_mm",
        "pure_max_error_mm",
    )
    with a.out.open("x", newline="") as f:
        if a.latent:
            fields += ("latent_max_error_mm",)
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for i in selected:
            with TemporaryDirectory(dir=a.out.parent) as tmp:
                writer.writerow(
                    {"position": i, **case(ids[i - 1], a.data, Path(tmp), a.latent)}
                )
            f.flush()

"""Measure paired sleeve repair and damage to previously acceptable vertices on frozen native cuts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from assemble_bilateral_disagreements import received
from assets.bodies.body_params import BodyParameters
from edit_repaired_cuff_fullness import redraft_spec
from replicate_cuff_edit_placement import mirrored_sleeves
from test_seams_after_coordinate_repair import manifests


def parity(v):
    return np.floor(v / 2 + 0.5).astype(np.int64) % 2


def compare(source, receipt):
    unit = 1000 / source["properties"]["units_in_meter"]
    symmetric = mirrored_sleeves(source, verify=True)
    errors = {k: [] for k in ("received", "midpoint", "parity_mid", "parity_keep")}
    bits = 0
    for h in ("f", "b"):
        names = [side + "_sleeve_" + h for side in ("left", "right")]
        orig, obs = [
            np.array([s["pattern"]["panels"][n]["vertices"] for n in names]) * unit
            for s in (source, receipt)
        ]
        order = (-np.arange(orig.shape[1])) % orig.shape[1]
        for v in (orig, obs):
            v[1] = v[1, order] * [-1, 1]
        l, r = obs
        mid = (l + r) / 2
        tag = parity(orig[0])
        left, right = parity(l) == tag, parity(r) == tag
        unique = left != right
        chosen = np.where(left, l, r)
        bits += tag.size
        for name in errors:
            estimate = obs
            if symmetric and name != "received":
                if name == "midpoint":
                    estimate = mid
                else:
                    estimate = np.where(
                        unique, chosen, mid if name == "parity_mid" else obs
                    )
            errors[name].extend(np.linalg.norm(estimate - orig, axis=-1).ravel())
    base = np.asarray(errors["received"])
    for name, values in errors.items():
        e = np.asarray(values)
        yield {
            "method": name,
            "symmetric": int(symmetric),
            "bits": int(name != "received")
            + (bits if symmetric and name.startswith("parity") else 0),
            "vertices": len(e),
            "rmse_mm": float(np.sqrt(np.mean(e**2))),
            "old_bad": int(sum(base > 3)),
            "rescued": int(sum((base > 3) & (e <= 3))),
            "injured": int(sum((base <= 3) & (e > 3))),
        }


def run(root, roster, data):
    with roster.open() as f:
        ranks = {int(r["position"]) for r in csv.DictReader(f) if r["included"] == "1"}
    if len(ranks) != 52:
        raise ValueError("Different cuff cohort")
    for view in ("broad", "original"):
        ids, _, paths = manifests(root, None, view)
        with paths[0].open() as fc, paths[1].open() as fd:
            for pos, (rid, cr, dr) in enumerate(
                zip(ids, map(json.loads, fc), map(json.loads, fd)), 1
            ):
                if pos not in ranks:
                    continue
                if not cr["id"] == dr["id"] == rid:
                    raise ValueError("Different frozen input")
                fields = {"view": view, "position": pos}
                parts = rid.split(":")[0].split("__")
                sid = parts[-1]
                folder = data.joinpath(*parts)
                src = json.loads((folder / (sid + "_specification.json")).read_bytes())
                cfg = yaml.safe_load(
                    (folder / (sid + "_design_params.yaml")).read_bytes()
                )["design"]
                body = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
                native = redraft_spec(sid, body, cfg, 1)
                try:
                    origin, damaged = received(src, native, cr, dr)
                except ValueError:
                    yield {**fields, "failure": "unreplayable"}
                    continue
                for row in compare(src if origin == "release" else native, damaged):
                    yield {**fields, "failure": "", **row}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "roster", "data", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(
            f,
            "view position failure method symmetric bits vertices rmse_mm old_bad rescued injured".split(),
        )
        w.writeheader()
        for r in run(a.root, a.roster, a.data):
            w.writerow(r)
            f.flush()

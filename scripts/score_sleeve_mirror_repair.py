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
from sleeve_outline_tag import cells, outline_tag, recover
from test_seams_after_coordinate_repair import manifests


STANDARD = ("received", "midpoint", "parity_mid", "parity_keep")
OUTLINES = ("received", "outline_4", "outline_8", "outline_16")


def summarize(path, methods=STANDARD):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for view in ("broad", "original"):
        subset = [r for r in rows if r["view"] == view]
        ranks = {r["position"] for r in subset}
        if len(ranks) != 52:
            raise ValueError("Incomplete frozen cohort")
        valid = [r for r in subset if not r["failure"]]
        base = {r["position"]: r for r in valid if r["method"] == "received"}
        if len(valid) != len(methods) * len(base) or len(subset) - len(valid) + len(base) != 52:
            raise ValueError("Incomplete method comparison")
        for method in methods:
            cases = [r for r in valid if r["method"] == method]
            if {r["position"] for r in cases} != set(base) or len(cases) != len(base):
                raise ValueError("Different paired designs")
            errors = np.array([float(r["rmse_mm"]) for r in cases])
            paired = errors - np.array(
                [float(base[r["position"]]["rmse_mm"]) for r in cases]
            )
            bounds = np.quantile(
                np.random.default_rng(323).choice(paired, (10000, len(paired))).mean(1),
                [0.025, 0.975],
            )
            counts = ["vertices", "old_bad", "rescued", "injured"]
            if method.startswith("outline_"):
                counts.extend(("panels", "covered", "matched", "false_matches"))
            yield {
                "view": view,
                "method": method,
                "planned_designs": 52,
                "scored_designs": len(cases),
                "mean_bits": np.mean([int(r["bits"]) for r in cases]),
                "mean_rmse_mm": errors.mean(),
                "delta_mm": paired.mean(),
                "lo95": bounds[0],
                "hi95": bounds[1],
                **{
                    k: sum(int(r[k]) for r in cases)
                    for k in counts
                },
            }


def parity(v):
    return np.floor(v / 2 + 0.5).astype(np.int64) % 2


def compare(source, receipt, methods=STANDARD):
    unit = 1000 / source["properties"]["units_in_meter"]
    symmetric = mirrored_sleeves(source, verify=True)
    errors = {k: [] for k in methods}
    coverage = {k: dict(panels=0, covered=0, matched=0, false_matches=0)
                for k in methods if k.startswith("outline_")}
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
        if symmetric:
            gain = np.sum((obs - orig) ** 2) - np.sum((mid - orig) ** 2)
            # Reflection makes corresponding pristine points coincide, up to the writer tolerance.
            discrepancy = np.max(np.abs(orig[0] - orig[1]))
            bound = discrepancy * np.abs(l - r).sum() + 1e-7
            if abs(gain - np.sum((l - r) ** 2) / 2) > bound:
                raise ValueError(
                    "Mirror projection disagrees with its squared-error identity"
                )
        tag = parity(orig[0])
        left, right = parity(l) == tag, parity(r) == tag
        unique = left != right
        chosen = np.where(left, l, r)
        bits += tag.size
        for name, arm_errors in errors.items():
            estimate = obs
            if symmetric and name != "received":
                if name.startswith("outline_"):
                    size = int(name.split("_")[1])
                    truth = cells(orig[0])
                    contains = np.all(np.any(np.all(cells(obs) == truth, axis=2), axis=0))
                    estimate, matches = recover(obs, outline_tag(truth, size), size)
                    tally = coverage[name]
                    tally["panels"] += 1
                    tally["covered"] += int(contains)
                    tally["matched"] += int(matches > 0)
                    tally["false_matches"] += int(not contains and matches > 0)
                elif name == "midpoint":
                    estimate = mid
                else:
                    estimate = np.where(
                        unique, chosen, mid if name == "parity_mid" else obs
                    )
            arm_errors.extend(np.linalg.norm(estimate - orig, axis=-1).ravel())
    base = np.asarray(errors["received"])
    for name, values in errors.items():
        e = np.asarray(values)
        yield {
            "method": name,
            "symmetric": int(symmetric),
            "bits": int(name != "received")
            + (bits if symmetric and name.startswith("parity") else 0)
            + (2 * int(name.split("_")[1]) if symmetric and name in coverage else 0),
            **coverage.get(name, {}),
            "vertices": len(e),
            "rmse_mm": float(np.sqrt(np.mean(e**2))),
            "old_bad": int(sum(base > 3)),
            "rescued": int(sum((base > 3) & (e <= 3))),
            "injured": int(sum((base <= 3) & (e > 3))),
        }


def run(root, roster, data, methods=STANDARD):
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
                for row in compare(src if origin == "release" else native, damaged, methods):
                    yield {**fields, "failure": "", **row}


if __name__ == "__main__":
    import sys

    if sys.argv[1:2] == ["--summarize"]:
        p = argparse.ArgumentParser()
        p.add_argument("--summarize", type=Path, required=True)
        p.add_argument("--outline-study", action="store_true")
        p.add_argument("output", type=Path)
        a = p.parse_args()
        results = list(summarize(a.summarize, OUTLINES if a.outline_study else STANDARD))
        with a.output.open("x", newline="") as f:
            w = csv.DictWriter(f, list(dict.fromkeys(k for r in results for k in r)))
            w.writeheader()
            w.writerows(results)
        sys.exit(0)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outline-study", action="store_true")
    for k in ("root", "roster", "data", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(
            f,
            [
                "view",
                "position",
                "failure",
                "method",
                "symmetric",
                "bits",
                "vertices",
                "rmse_mm",
                "old_bad",
                "rescued",
                "injured",
            ] + (["panels", "covered", "matched", "false_matches"] if a.outline_study else []),
        )
        w.writeheader()
        for r in run(a.root, a.roster, a.data, OUTLINES if a.outline_study else STANDARD):
            w.writerow(r)
            f.flush()

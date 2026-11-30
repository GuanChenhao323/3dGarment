"""Test whether wrist-limited drawings determine their next native cuff width."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path

import yaml
from assets.bodies.body_params import BodyParameters
from cuff_profile_code import MIN_CHANGE
from edit_repaired_cuff_fullness import circumference, cuff_roster, joints, redraft_spec
from test_frozen_seam_memory import sha
from test_hidden_sleeve_length import solver_hash

from sewable.core.pattern import load_garmentcode


def quantize(value, lo, hi, bits):
    bins = 1 << bits
    if not lo - 1e-5 <= value <= hi + 1e-5 or hi < lo:
        raise ValueError("Scalar outside the registered interval")
    if hi == lo:
        return 0
    return min(bins - 1, max(0, int((value - lo) / (hi - lo) * bins)))


def center(code, lo, hi, bits):
    if not 0 <= code < 1 << bits:
        raise ValueError("Invalid cuff response symbol")
    return lo + (code + 0.5) * (hi - lo) / (1 << bits)


def width_response(code, wrist, change, bits):
    if change < MIN_CHANGE:
        raise ValueError("Edit below the calibrated range")
    largest = center(code, wrist, wrist / MIN_CHANGE, bits)
    return max(wrist, largest * MIN_CHANGE / change)


def dimensions(spec):
    cut = load_garmentcode(spec)
    refs = [joints(cut, side)[0] for side in ("left", "right")]
    measurements = [[circumference(cut, group, k) for k in (0, 1)] for group in refs]
    if max(abs(a - b) for a, b in zip(*measurements, strict=True)) > 1e-5:
        raise ValueError("Study assumes equal left and right drafting parameters")
    return measurements[0]


def inspect(folder, sid):
    cfg = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())["design"]
    body = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
    wrist = 10 * body["wrist"]
    rule = cfg["sleeve"]["cuff"]["top_ruffle"]
    if cfg["left"]["enable_asym"]["v"]:
        raise ValueError("Different left and right programs")
    source = redraft_spec(sid, body, cfg, 1.0)
    length, current = dimensions(source)
    rmin, rmax = rule["range"]
    # Leave a tiny distance inside the floor to avoid switching branches on rounding.
    lo = max(rmin / MIN_CHANGE, length / wrist * (1 + 1e-8))
    hi = rmax
    base = {"authored_at_wrist": int(abs(current - wrist) < 1e-5)}
    if lo >= hi:
        return {**base, "eligible": 0}, []
    variants = [("low", lo), ("middle", (lo + hi) / 2), ("high", hi)]
    sources, targets, scores = {}, {}, []
    for name, r in variants:
        design = deepcopy(cfg)
        design["sleeve"]["cuff"]["top_ruffle"]["v"] = r
        drafts = {
            c: redraft_spec(sid, body, design, c) for c in (1.0, 0.95, MIN_CHANGE)
        }
        sources[name] = solver_hash(drafts[1.0])
        measured = {}
        for c, spec in drafts.items():
            opening, measured[c] = dimensions(spec)
            if (
                abs(length - opening) > 1e-5
                or abs(measured[c] - max(wrist, length / (c * r))) > 1e-5
            ):
                raise ValueError(
                    "Native redraft disagrees with the fixed-opening model"
                )
        if abs(measured[1.0] - wrist) > 1e-5:
            raise ValueError("Did not reach the wrist floor")
        targets[name] = measured[MIN_CHANGE]
        for bits in (0, 1, 2, 3):
            # The response encoder sees a calibration redraft. Its receiver sees only
            # the symbol, shared avatar wrist, edit multiplier and fixed protocol.
            symbol = quantize(measured[MIN_CHANGE], wrist, wrist / MIN_CHANGE, bits)
            pcode = quantize(r, rmin, rmax, bits)
            domain_code = quantize(r, lo, hi, bits)
            domain_ratio = center(domain_code, lo, hi, bits)
            min_width, max_width = (
                max(wrist, length / (MIN_CHANGE * q)) for q in (hi, lo)
            )
            range_code = quantize(measured[MIN_CHANGE], min_width, max_width, bits)
            endpoint = center(range_code, min_width, max_width, bits)
            for c in (0.95, MIN_CHANGE):
                score = abs(width_response(symbol, wrist, c, bits) - measured[c])
                bound = (
                    wrist * (1 / MIN_CHANGE - 1) / (2 * (1 << bits)) * MIN_CHANGE / c
                )
                if score > bound + 1e-5:
                    raise ValueError("Exceeded the width-response error bound")
                rhat = center(pcode, rmin, rmax, bits)
                scores.append(
                    {
                        "variant": name,
                        "change": c,
                        "bits": bits,
                        "symbol": symbol,
                        "response_error_mm": score,
                        "admissible_ratio_error_mm": abs(
                            max(wrist, length / (domain_ratio * c)) - measured[c]
                        ),
                        "admissible_response_error_mm": abs(
                            max(wrist, endpoint * MIN_CHANGE / c) - measured[c]
                        ),
                        "bound_mm": bound,
                        "ratio_error_mm": abs(
                            max(wrist, length / (rhat * c)) - measured[c]
                        ),
                        "apparent_error_mm": abs(wrist / c - measured[c]),
                    }
                )
    gap = abs(targets["low"] - targets["high"])
    return {
        **base,
        "eligible": 1,
        "identical_sources": int(len(set(sources.values())) == 1),
        "identical_endpoints": int(sources["low"] == sources["high"]),
        "target_gap_mm": gap,
        "endpoint_lower_bound_mm": gap / 2 if sources["low"] == sources["high"] else "",
    }, scores


def roster(root, cohort, assembly, fresh):
    ranks = cuff_roster(cohort, assembly)
    if cohort == "fresh":
        manifest = json.loads((fresh / "protocol.json").read_text())
        if sha(fresh / "clean.jsonl") != manifest["subsets"]["clean"]:
            raise ValueError("Changed independent source roster")
    else:
        path = root / (
            "clean" if cohort == "broad" else "paired_replication128/pred_clean"
        )
        manifest = json.loads((path / "batch_protocol.json").read_text())
    ids = manifest["ids"]
    for rank, registered in ranks.items():
        rid = ids[rank - 1]
        if registered not in (None, rid):
            raise ValueError("Wrong development garment")
        yield rank, rid.split(":")[0].split("__")


def run(a):
    a.out.mkdir(exist_ok=False, parents=True)
    with (
        (a.out / "cohorts.csv").open("x", newline="") as cases,
        (a.out / "errors.csv").open("x", newline="") as errors,
    ):
        w = csv.DictWriter(
            cases,
            [
                "cohort",
                "position",
                "authored_at_wrist",
                "eligible",
                "identical_sources",
                "identical_endpoints",
                "target_gap_mm",
                "endpoint_lower_bound_mm",
            ],
        )
        w.writeheader()
        sw = None
        for cohort in ("broad", "replication", "fresh"):
            for rank, components in roster(a.root, cohort, a.assembly, a.fresh):
                result, scores = inspect(
                    a.dataset.joinpath(*components), components[-1]
                )
                w.writerow({"cohort": cohort, "position": rank, **result})
                for row in scores:
                    result = {"cohort": cohort, "position": rank, **row}
                    if sw is None:
                        sw = csv.DictWriter(errors, list(result))
                        sw.writeheader()
                    sw.writerow(result)
                cases.flush()
                errors.flush()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "assembly", "fresh", "dataset", "out"):
        cli.add_argument(field, type=Path)
    run(cli.parse_args())

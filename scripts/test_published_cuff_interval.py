"""Evaluate inferred cuff-height intervals on previously registered published sleeve edits."""

import argparse
import json
from pathlib import Path

import duckdb
from edit_finished_sleeve_band import RIGHT, band_heights, edit
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from resolve_source_cuff_interval import (
    allocation_bits,
    endpoint_messages,
    feasible_band,
    specify,
)
from score_generated_aipparel_sleeves import reorigin
from test_external_sleeve_length_handoffs import measurements
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def run(a):
    reg = read(a.roster / "registration.json")
    ids = [Path(c["gid"]).name for c in reg["cases"]]
    with duckdb.connect(config={"threads": 1}) as db:
        edits = dict(
            db.execute(
                "SELECT idx,edited_pattern FROM read_parquet(?) WHERE idx IN (SELECT unnest(?))",
                [str(a.snapshot / "gcd-mm.parquet"), ids],
            ).fetchall()
        )
    rows = []
    for c in reg["cases"]:
        folder = a.data / c["gid"]
        sid = folder.name
        sp = a.roster / f"source_{c['rank']}.json"
        bp = folder / (sid + "_body_measurements.yaml")
        dp = folder / (sid + "_design_params.yaml")
        if any(
            digest(path) != c[k]
            for k, path in (("design", dp), ("source", sp), ("body", bp))
        ):
            raise ValueError("Changed registered inputs")
        source = read(sp)
        target = {"pattern": json.loads(edits[sid]), "properties": source["properties"]}
        arm = 10 * load_yaml(bp)["body"]["arm_length"]
        p, q = load_garmentcode(source), load_garmentcode(target)
        m, n = measurements(p, arm), measurements(q, arm)
        bands, goal = band_heights(p), band_heights(q)
        meta = {"rank": c["rank"]}
        if not all((m, n, bands, goal)):
            rows.append(dict(**meta, status="missing_landmark"))
            continue
        r, d = m["right_sleeve_f"][:2]
        b = bands[RIGHT]
        h = goal[RIGHT]
        t = n["right_sleeve_f"][0] + h
        try:
            interval = feasible_band(r, b, t, d, arm)
        except ValueError:
            rows.append(dict(**meta, status="outside_native_source_envelope"))
            continue
        bits = allocation_bits(interval)
        meta.update(
            low_mm=interval[0],
            high_mm=interval[1],
            source_band_mm=b,
            target_band_mm=h,
            finished_mm=t,
            in_interval=int(interval[0] - 0.2 <= h <= interval[1] + 0.2),
        )
        # Only this diagnostic reads the authored upper limit.
        cap = arm * load_yaml(dp)["design"]["sleeve"]["cuff"]["cuff_len"]["v"]
        ref = load_garmentcode(reorigin(target))
        if a.endpoints:
            for label, count, symbol, height in endpoint_messages(h, interval):
                out = edit(source, arm, t, split=(t - height, height))
                rows.append(
                    dict(
                        **meta,
                        method=label,
                        extra_bits=count,
                        symbol=symbol,
                        band_error_mm=abs(height - h),
                        **score(reorigin(out), ref),
                    )
                )
            continue
        for label, count in (
            ("fixed", 0),
            ("midpoint", 0),
            ("interval_three", 3),
            ("adaptive", bits),
            ("declared", 0),
        ):
            symbol = None
            if label == "declared":
                out = edit(source, arm, t, cap=cap)
            elif label == "fixed":
                out = edit(source, arm, t)
            else:
                symbol, height = specify(h, interval, count)
                out = edit(source, arm, t, split=(t - height, height))
            rband = band_heights(load_garmentcode(out))[RIGHT]
            rows.append(
                dict(
                    **meta,
                    method=label,
                    extra_bits=count,
                    symbol=symbol,
                    band_error_mm=abs(rband - h),
                    **score(reorigin(out), ref),
                )
            )
    save(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "snapshot", "roster", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--endpoints", action="store_true")
    run(p.parse_args())

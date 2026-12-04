"""Record an observable cuff response before seeing an edit; compare equal-bit parameter archives."""

import argparse
import json
from pathlib import Path

import duckdb
from edit_finished_sleeve_band import RIGHT, band_heights, edit
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from resolve_source_cuff_interval import maximum_band
from score_generated_aipparel_sleeves import reorigin
from sleeve_length_feedback import decode, encode
from test_external_sleeve_length_handoffs import measurements
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def archive(a):
    reg = read(a.roster / "registration.json")
    rows = []
    for c in reg["cases"]:
        f = a.data / c["gid"]
        sid = f.name
        dp = f / (sid + "_design_params.yaml")
        bp = f / (sid + "_body_measurements.yaml")
        sp = a.roster / f"source_{c['rank']}.json"
        if any(
            digest(p) != c[k] for p, k in ((sp, "source"), (dp, "design"), (bp, "body"))
        ):
            raise ValueError("Registered inputs changed")
        arm = 10 * load_yaml(bp)["body"]["arm_length"]
        sleeve = load_yaml(dp)["design"]["sleeve"]
        leaf = sleeve["length"]
        pmax = leaf["range"][1]
        pat = load_garmentcode(read(sp))
        m = measurements(pat, arm)
        r, d = m["right_sleeve_f"][:2]
        h = band_heights(pat)[RIGHT]
        if h > maximum_band(r + h, d, arm) + 0.2:
            raise ValueError("Source outside model")
        known = h < maximum_band(r + h, d, arm) - 0.2
        maximum = 0.7 * arm * pmax
        # Source-only calibration: measure the actual redrafted cuff.
        probe = native_spec(
            c["gid"].replace("/", "__"), f, None, length_multiplier=pmax / leaf["v"]
        )
        measured = band_heights(load_garmentcode(probe))[RIGHT]
        declared = arm * sleeve["cuff"]["cuff_len"]["v"]
        if measured < h - 0.2 or measured > maximum + 0.2:
            raise ValueError("Calibration lies outside source interval")
        base = {
            "rank": c["rank"],
            "source": c["source"],
            "arm_mm": arm,
            "denominator_mm": d,
            "observed_band_mm": h,
            "known": int(known),
            "calibration_mm": measured,
        }
        for meth, val, hi in (
            ("calibration", measured, maximum),
            ("parameter", declared, arm * sleeve["cuff"]["cuff_len"]["range"][1]),
        ):
            for bits in (5, 8, 10, 0):
                rate = 0 if known else bits
                symbol = None
                if known:
                    predicted = h
                elif bits == 0:
                    predicted = val
                elif hi <= h:
                    predicted = h
                    rate = 0
                else:
                    symbol = encode(val, bits, "absolute", interval=(h, hi))
                    predicted = decode(symbol, bits, "absolute", interval=(h, hi))
                rows.append(
                    dict(
                        **base,
                        method=meth,
                        budget=bits or "exact",
                        stored_bits=rate if known or bits else None,
                        symbol=symbol,
                        decoded_limit_mm=predicted,
                    )
                )
    record_json(
        a.roster / "cuff_probe_archive.json",
        {"registry": digest(a.roster / "registration.json"), "packets": rows},
    )


def grade(a):
    reg = read(a.roster / "registration.json")
    pack = read(a.roster / "cuff_probe_archive.json")
    if digest(a.roster / "registration.json") != pack["registry"]:
        raise ValueError("Archive from different registry")
    ids = [Path(c["gid"]).name for c in reg["cases"]]
    with duckdb.connect(config={"threads": 1}) as db:
        targets = dict(
            db.execute(
                "SELECT idx,edited_pattern FROM read_parquet(?) WHERE idx IN (SELECT unnest(?))",
                [str(a.snapshot / "gcd-mm.parquet"), ids],
            ).fetchall()
        )
    rows = []
    for c in reg["cases"]:
        sid = Path(c["gid"]).name
        sp = a.roster / f"source_{c['rank']}.json"
        if digest(sp) != c["source"]:
            raise ValueError("Source changed")
        source = read(sp)
        target = {
            "pattern": json.loads(targets[sid]),
            "properties": source["properties"],
        }
        q = load_garmentcode(target)
        ref = load_garmentcode(reorigin(target))
        cache = {}
        for rec in (r for r in pack["packets"] if r["rank"] == c["rank"]):
            arm = rec["arm_mm"]
            m = measurements(q, arm)
            bands = band_heights(q)
            if not m or not bands:
                rows.append(
                    {
                        "rank": c["rank"],
                        "method": rec["method"],
                        "budget": rec["budget"],
                        "status": "missing_landmark",
                    }
                )
                continue
            truth = bands[RIGHT]
            t = m["right_sleeve_f"][0] + truth
            h = min(
                maximum_band(t, rec["denominator_mm"], arm), rec["decoded_limit_mm"]
            )
            if h not in cache:
                out = edit(source, arm, t, split=(t - h, h))
                cache[h] = score(reorigin(out), ref)
            info = {k: v for k, v in rec.items() if k != "source"}
            rows.append(
                dict(**info, finished_mm=t, band_error_mm=abs(h - truth), **cache[h])
            )
    save(a.roster / "cuff_probe_scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("archive", "grade"))
    for k in ("data", "snapshot", "roster"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    (archive if a.stage == "archive" else grade)(a)

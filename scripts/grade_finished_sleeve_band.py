"""Evaluate identical finished-length messages with a fixed or source-constrained cuff."""

import argparse
import csv
from pathlib import Path

from edit_finished_sleeve_band import RIGHT, band_heights, edit
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from score_generated_aipparel_sleeves import reorigin
from sleeve_length_feedback import decode_feasible_residue, encode
from test_external_sleeve_length_handoffs import MINIMUM_EDITED_REACH_MM, measurements
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def run(a):
    registry = a.roster / "registration.json"
    reg = read(registry)
    manifest = read(a.inputs / "input_manifest.json")
    targets = read(a.targets / "registered.json")
    if not (manifest["registry"] == targets["registry"] == digest(registry)):
        raise ValueError("Registry mismatch")
    hashes = {(r["history"], r["rank"]): r["target"] for r in targets["targets"]}
    with a.priors.open() as f:
        prior = {
            (r["history"], int(r["rank"]), r["mode"]): r
            for r in csv.DictReader(f)
            if r["method"] == "generator_size"
        }
    rows = []
    for row in manifest["rows"]:
        h, n, mode = row["history"], row["rank"], row["mode"]
        meta = {"history": h, "rank": n, "mode": mode}
        c = reg["cases" if h == "gather" else "published_plain"][n - 1]
        d = a.data.joinpath(*c["gid"].split("__"))
        design = d / (d.name + "_design_params.yaml")
        if digest(design) != c["design"]:
            raise ValueError("Source parameters changed")
        cfg = load_yaml(design)["design"]
        if (
            cfg["left"]["enable_asym"]["v"]
            or cfg["sleeve"]["cuff"]["type"]["v"] != "CuffBand"
        ):
            rows.append(dict(**meta, status="outside_symmetric_band_family"))
            continue
        if not row["relative"]:
            rows.append(dict(**meta, status="input_unavailable"))
            continue
        tp = a.targets / f"{h}{n}.json"
        sp = a.inputs / row["relative"]
        if digest(sp) != row["source_sha256"] or digest(tp) != hashes[h, n]:
            raise ValueError("Geometry hash mismatch")
        src, target = read(sp), read(tp)
        orig, end = load_garmentcode(src), load_garmentcode(target)
        bands, goal = band_heights(orig), band_heights(end)
        if not bands or not goal:
            rows.append(dict(**meta, status="band_geometry_unavailable"))
            continue
        arm = (
            10
            * load_yaml(d / (d.name + "_body_measurements.yaml"))["body"]["arm_length"]
        )
        cap = arm * cfg["sleeve"]["cuff"]["cuff_len"]["v"]
        tgt = measurements(end, arm)["right_sleeve_f"][0]
        total = tgt + goal[RIGHT]
        prediction = float(prior[h, n, mode]["reach_mm"]) + bands[RIGHT]
        sym = encode(total, 5, "residue")
        msg = decode_feasible_residue(sym, 5, prediction, MINIMUM_EDITED_REACH_MM)
        ref = load_garmentcode(reorigin(target))
        for label, received, limit, both in (
            ("exact_total_fixed", total, None, None),
            ("exact_total_contract", total, cap, None),
            ("five_total_fixed", msg, None, None),
            ("five_total_contract", msg, cap, None),
            ("exact_split", total, None, (tgt, goal[RIGHT])),
        ):
            doc = edit(src, arm, received, cap=limit, split=both)
            out = load_garmentcode(doc)
            actual = measurements(out, arm)["right_sleeve_f"][0]
            height = band_heights(out)[RIGHT]
            rows.append(
                dict(
                    **meta,
                    method=label,
                    band_limit_mm=cap,
                    source_band_mm=bands[RIGHT],
                    target_band_mm=goal[RIGHT],
                    target_main_mm=tgt,
                    target_finished_mm=total,
                    symbol=sym,
                    decoded_mm=received,
                    band_mm=height,
                    main_mm=actual,
                    finished_error_mm=abs(actual + height - total),
                    **score(reorigin(doc), ref),
                )
            )
    save(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "roster", "inputs", "targets", "priors", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())

"""Reuse one donor calibration record for two native edits of the individually sized sleeve."""

import argparse
from functools import partial
from pathlib import Path

from edit_finished_sleeve_band import RIGHT, band_heights, resize_bands
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import key, load_yaml
from score_generated_aipparel_sleeves import reorigin
from test_external_sleeve_length_handoffs import measurements, set_panel_reaches
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def main(a):
    reg = read(a.roster / "registration.json")
    pack = read(a.roster / "cuff_probe_archive.json")
    if pack["registry"] != digest(a.roster / "registration.json"):
        raise ValueError("Changed donor archive")
    pairs = []
    for c in reg["cases"]:
        batch, _, sid = Path(c["gid"]).parts
        src = a.data / c["gid"]
        dest = a.data / batch / "random_body" / sid
        design = dest / (sid + "_design_params.yaml")
        body = dest / (sid + "_body_measurements.yaml")
        row = {"rank": c["rank"]}
        if not design.is_file() or not body.is_file():
            pairs.append(dict(**row, status="missing_counterpart"))
            continue
        orig_design = src / design.name
        orig_body = src / body.name
        if digest(orig_design) != c["design"] or digest(orig_body) != c["body"]:
            raise ValueError("Donor source no longer matches the frozen record")
        if load_yaml(design) != load_yaml(orig_design):
            pairs.append(dict(**row, status="different_design"))
            continue
        if load_yaml(body)["body"] == load_yaml(orig_body)["body"]:
            pairs.append(dict(**row, status="same_body"))
            continue
        pairs.append(
            dict(
                **row,
                status="registered",
                gid=str(dest.relative_to(a.data)),
                body=digest(body),
                body_key=key(load_yaml(body)["body"]),
                design=digest(design),
            )
        )
    roster_path = a.roster / "paired_cuff_sizes.json"
    record_json(
        roster_path,
        {"archive": digest(a.roster / "cuff_probe_archive.json"), "cases": pairs},
    )
    if a.prepare_only:
        return
    rows = []
    for c in pairs:
        rank = c["rank"]
        if c["status"] != "registered":
            rows.append({"rank": rank, "status": c["status"]})
            continue
        folder = a.data / c["gid"]
        sid = folder.name
        sleeve = load_yaml(folder / (sid + "_design_params.yaml"))["design"]["sleeve"]
        arm = (
            10
            * load_yaml(folder / (sid + "_body_measurements.yaml"))["body"][
                "arm_length"
            ]
        )
        leaf = sleeve["length"]
        draft = partial(native_spec, c["gid"].replace("/", "__"), folder, None)
        source = draft(length_multiplier=0.1 / leaf["v"])
        pat = load_garmentcode(source)
        m = measurements(pat, arm)
        bands = band_heights(pat)
        if not bands or not m:
            rows.append({"rank": rank, "status": "missing_landmark"})
            continue
        data = {
            str(r["budget"]): r
            for r in pack["packets"]
            if r["rank"] == rank and r["method"] == "calibration"
        }
        for param in (0.12, 1.0):
            ref = load_garmentcode(reorigin(draft(length_multiplier=param / leaf["v"])))
            ref_band = band_heights(ref)[RIGHT]
            cb = 0.7 * arm * param
            limits = [
                ("received_fixed", bands[RIGHT]),
                ("default_fraction", 0.1 * arm),
                ("unscaled_calibration_5", data["5"]["decoded_limit_mm"]),
                ("declared", arm * sleeve["cuff"]["cuff_len"]["v"]),
            ]
            limits.extend(
                ("scaled_calibration_" + b, arm * r["decoded_limit_mm"] / r["arm_mm"])
                for b, r in data.items()
            )
            if a.parameter_control:
                limits = [
                    (
                        "scaled_parameter_" + str(row["budget"]),
                        arm * row["decoded_limit_mm"] / row["arm_mm"],
                    )
                    for row in pack["packets"]
                    if row["rank"] == rank
                    and row["method"] == "parameter"
                    and row["budget"] in (5, 8, 10)
                ]
            cache = {}
            for method, limit in limits:
                h = min(cb, limit) if method != "received_fixed" else limit
                if h not in cache:
                    goals = {k: v[1] * param - h for k, v in m.items()}
                    out = set_panel_reaches(source, load_garmentcode(source), m, goals)
                    out = resize_bands(out, bands, h)
                    cache[h] = score(reorigin(out), ref)
                rows.append(
                    dict(
                        rank=rank,
                        body=c["body_key"],
                        arm_mm=arm,
                        donor_arm_mm=data["5"]["arm_mm"],
                        parameter=param,
                        method=method,
                        band_error_mm=abs(ref_band - h),
                        **cache[h],
                    )
                )
    output = (
        "cuff_size_parameter_control.csv"
        if a.parameter_control
        else "cuff_size_transfer.csv"
    )
    save(a.roster / output, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("roster", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--parameter-control", action="store_true")
    main(p.parse_args())

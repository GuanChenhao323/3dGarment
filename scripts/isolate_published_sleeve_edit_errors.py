"""Isolate length propagation, sleeve shape and other-panel errors on matched official edits."""

import argparse
import csv
from copy import deepcopy
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from score_generated_aipparel_sleeves import reorigin
from test_external_sleeve_length_handoffs import (
    NAMES,
    lengthen,
    measurements,
    set_panel_reaches,
)
from test_paired_release_grading import comparable, score
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def run(a):
    regfile = a.roster / "registration.json"
    reg = read(regfile)
    manifest = read(a.inputs / "input_manifest.json")
    targets = read(a.targets / "registered.json")
    if not (manifest["registry"] == digest(regfile) == targets["registry"]):
        raise ValueError("Unmatched evaluation registries")
    hashes = {(r["history"], r["rank"]): r["target"] for r in targets["targets"]}
    with a.oracle.open() as f:
        official = {
            (r["history"], int(r["rank"]), r["mode"]): r for r in csv.DictReader(f)
        }
    rows = []
    for r in manifest["rows"]:
        h, n, mode = r["history"], r["rank"], r["mode"]
        pre = {"history": h, "rank": n, "mode": mode}
        expected = official[h, n, mode]
        if r["relative"] is None:
            if expected["status"] != "input_unavailable":
                raise ValueError("Missingness differs")
            rows.append(dict(**pre, status="input_unavailable"))
            continue
        sp = a.inputs / r["relative"]
        tp = a.targets / f"{h}{n}.json"
        if digest(sp) != r["source_sha256"] or digest(tp) != hashes[h, n]:
            raise ValueError("Unregistered paper")
        src, tgt = read(sp), read(tp)
        gid = reg["cases" if h == "gather" else "published_plain"][n - 1]["gid"]
        folder = a.data.joinpath(*gid.split("__"))
        arm = (
            10
            * load_yaml(folder / (folder.name + "_body_measurements.yaml"))["body"][
                "arm_length"
            ]
        )
        orig, ref = load_garmentcode(src), load_garmentcode(tgt)
        desired = {k: m[0] for k, m in measurements(ref, arm).items()}
        single = lengthen(src, arm, desired["right_sleeve_f"], "fraction")
        native = load_garmentcode(src)
        four = set_panel_reaches(src, native, measurements(native, arm), desired)
        variants = {"single_reach": single, "four_reaches": four}
        if comparable(orig, ref):
            exact_sleeves = deepcopy(src)
            for k in NAMES:
                exact_sleeves["pattern"]["panels"][k] = deepcopy(
                    tgt["pattern"]["panels"][k]
                )
            variants["target_sleeves_only"] = exact_sleeves
        else:
            rows.append(
                dict(
                    **pre,
                    method="target_sleeves_only",
                    status="different_topology",
                    full=0,
                )
            )
        ref2 = load_garmentcode(reorigin(tgt))
        for method, doc in variants.items():
            lengths = measurements(load_garmentcode(doc), arm)
            g = score(reorigin(doc), ref2)
            if method == "single_reach" and g["full"] != int(expected["reorigin_full"]):
                raise ValueError("Single-reach oracle replay mismatch")
            rows.append(
                dict(
                    **pre,
                    method=method,
                    max_four_reach_error_mm=max(
                        abs(m[0] - desired[k]) for k, m in lengths.items()
                    ),
                    **g,
                )
            )
    save(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "roster", "inputs", "targets", "oracle", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())

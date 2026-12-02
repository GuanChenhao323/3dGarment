"""Hold the repaired cutting lines fixed while re-anchoring the sleeve assembly to the torso."""

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import yaml
from audit_sleeve_floor_information import ordered
from drape_indistinguishable_sleeves import tracks, errors
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from localize_sleeve_damage import digest
from place_graded_cuff import move_sleeves
from prepare_recovered_drapes import record_json
from resolve_plain_sleeve_reach import table


def geometry(spec):
    copy = deepcopy(spec)
    for panel in copy["pattern"]["panels"].values():
        panel.pop("rotation", None)
        panel.pop("translation", None)
    return copy


def main(a):
    c = read(a.study / "registration.json")["cases"][9]
    if c["ordinal"] != 114:
        raise ValueError("Different witness")
    gid = c["gid"]
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    length = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
        "design"
    ]["sleeve"]["length"]["v"]
    k = next(
        float(x["length"])
        for x in table(a.study / "target_reach.csv")
        if x["policy"] == "no_query" and round(float(x["plain_mm"])) == 52
    )
    source = ordered(native_spec(gid, folder, 1.2, length_multiplier=k / length))
    filename = sid + "_specification.json"
    protocol = read(a.prior / "protocol.json")
    paths = {k: a.prior / k / filename for k in protocol["cuts"]}
    if any(digest(p) != protocol["cuts"][k] for k, p in paths.items()):
        raise ValueError("Different native input or CAD action")
    res = yaml.safe_load((a.prior / "matched.yaml").read_text())["sim"]["config"][
        "resolution_scale"
    ]
    a.out.mkdir(exist_ok=True, parents=True)
    old = read(a.prior / "initial.json")
    targets = {h: tracks(paths[f"native{h}"], arm, res, a.out) for h in (52, 60)}
    rows = []
    hashes = {}
    for name in ("none", "bit52", "bit60"):
        baseline = read(paths[name])
        variants = dict(inherited=baseline)
        for policy in ("anchor", "follow"):
            for axes in ("XYZ", "xyz"):
                variants[policy + "_" + axes] = move_sleeves(
                    source, baseline, cap_mode=policy, axes=axes
                )
        for h in (52, 60):
            ref = read(paths[f"native{h}"])
            variant = deepcopy(baseline)
            for n, p in variant["pattern"]["panels"].items():
                for key in ("rotation", "translation"):
                    p[key] = ref["pattern"]["panels"][n][key]
            variants[f"target_pose_{h}"] = variant
        for policy, v in variants.items():
            if geometry(v) != geometry(baseline):
                raise ValueError("Placement changed cutting lines or stitches")
            key = name + "_" + policy
            path = a.out / key / filename
            path.parent.mkdir(exist_ok=True)
            registered_spec(path, v, create=True)
            hashes[key] = digest(path)
            geom = tracks(path, arm, res, a.out)
            for h, target in targets.items():
                if policy.startswith("target_pose") and policy != f"target_pose_{h}":
                    continue
                err = errors(geom, target)
                if policy == "inherited":
                    past = next(
                        x for x in old if x["reference"] == h and x["action"] == name
                    )
                    if any(abs(err[k] - past[k]) > 1e-5 for k in err):
                        raise ValueError("Initial assembly replay failed")
                rows.append(dict(reference=h, action=name, placement=policy, **err))
    record_json(
        a.out / "protocol.json",
        dict(
            prior=digest(a.prior / "protocol.json"),
            source=digest(Path(__file__)),
            cuts=hashes,
            primary="follow_XYZ",
            placement_only=True,
        ),
    )
    with (a.out / "scores.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "prior", "out"):
        p.add_argument(k, type=Path)
    main(p.parse_args())

"""Test whether opposite, single-sided native sleeve edits can produce the exact same received paper."""

import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_published_sleeve_substitutions import sleeve_geometry
from audit_sleeve_floor_information import ordered
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from test_external_sleeve_length_handoffs import NAMES
from test_published_plain_length_collisions import targets
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import geometry_text


def replace_side(source, donor, side):
    mixed = sleeve_geometry(source, donor)
    if mixed is not None:
        for k in NAMES:
            if not k.startswith(side + "_"):
                mixed["pattern"]["panels"][k] = deepcopy(source["pattern"]["panels"][k])
    return mixed


def geometry(doc, placement=True):
    return geometry_text(
        load_garmentcode(doc), stitch_lengths=True, include_placement=placement
    )


def without_placements(doc):
    d = deepcopy(ordered(doc))
    for panel in d["pattern"]["panels"].values():
        panel.pop("rotation", None)
        panel.pop("translation", None)
    return d


def run(a):
    frozen = read(a.frozen / "protocol.json")
    if frozen["source"] != digest(a.study / "registration.json"):
        raise ValueError("Different source roster")
    rows = []
    for n, h, c, intervention in roster(a):
        f = a.dataset.joinpath(*c["gid"].split("__"))
        config = f / (f.name + "_design_params.yaml")
        if digest(config) != c["design"]:
            raise ValueError("Changed source settings")
        d = load_yaml(config)["design"]
        q = c["truth"] if h == "gather" else intervention
        leaf = d["sleeve"]["connect_ruffle"]
        if (
            d["left"]["enable_asym"]["v"]
            or not 1.0 < q <= 1.2
            or not (leaf["range"][0] <= 1.0 and min(1.2, q + 0.05) <= leaf["range"][1])
        ):
            raise ValueError("Unsupported source pair")
        plain = native_spec(c["gid"], f, 1.0)
        gathered = native_spec(c["gid"], f, q)
        later = native_spec(c["gid"], f, min(1.2, q + 0.05))
        bounds = {
            stage: targets(plain, other)
            for stage, other in (("repair", gathered), ("edit", later))
        }
        for side, other in (("left", "right"), ("right", "left")):
            from_plain = replace_side(plain, gathered, side)
            from_gather = replace_side(gathered, plain, other)
            ok = from_plain is not None and from_gather is not None
            checks = {
                "supported": int(ok),
                "same_native": None,
                "same_native_sorted": None,
                "same_serialized": None,
                "same_serialized_sorted": None,
            }
            if ok:
                checks.update(
                    same_native=int(from_plain == from_gather),
                    same_native_sorted=int(ordered(from_plain) == ordered(from_gather)),
                    same_serialized=int(geometry(from_plain) == geometry(from_gather)),
                    same_serialized_sorted=int(
                        geometry(ordered(from_plain)) == geometry(ordered(from_gather))
                    ),
                )
            if a.audit_placements:
                checks["same_flat_native_sorted"] = (
                    int(
                        without_placements(from_plain)
                        == without_placements(from_gather)
                    )
                    if ok
                    else None
                )
                checks["same_flat_geometry_sorted"] = (
                    int(
                        geometry(ordered(from_plain), False)
                        == geometry(ordered(from_gather), False)
                    )
                    if ok
                    else None
                )
                checks["different_sleeve_placements"] = (
                    sum(
                        any(
                            from_plain["pattern"]["panels"][k].get(field)
                            != from_gather["pattern"]["panels"][k].get(field)
                            for field in ("translation", "rotation")
                        )
                        for k in NAMES
                    )
                    if ok
                    else None
                )
            for stage, distance in bounds.items():
                rows.append(
                    dict(
                        rank=n,
                        enrollment=h,
                        gathered_side=side,
                        operation=stage,
                        fullness=q,
                        **checks,
                        common_error_lower_mm=distance.get("common_error_lower_mm"),
                        rigid_common_lower_mm=distance.get("rigid_common_lower_mm"),
                    )
                )
    with TemporaryDirectory(dir=a.output.parent) as td:
        p = Path(td) / "scores.csv"
        save(p, rows)
        p.replace(a.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "study", "frozen", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--audit-placements", action="store_true")
    run(p.parse_args())

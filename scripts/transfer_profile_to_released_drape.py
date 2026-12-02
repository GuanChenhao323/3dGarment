"""Test the same calibrated sleeve response on each garment's independent published simulation."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from bound_pattern_contour_distance import contour_bounds
from compare_sleeve_width_profiles import SITES, closest
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from measure_front_edit_disagreement import file_functions
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from sleeve_candidate_width import candidate_geodesics
from sleeve_query_geometry import rounded
from test_full_range_sleeve_profile import extend, project
from test_three_sleeve_actions import measure
from test_transverse_sleeve_tape import observed_lines


def points_outside(choice, reading, nodes, profile):
    if choice is None:
        return None
    if abs(choice - nodes[0]) < 1e-10:
        end, inner = profile[0], profile[1]
    elif abs(choice - nodes[-1]) < 1e-10:
        end, inner = profile[-1], profile[-2]
    else:
        return False
    return (
        sum((y - e) * (e - v) for y, e, v in zip(reading, end, inner, strict=True))
        > 1e-8
    )


def extended_profiles(nodes, flat, calibrated, outputs, work, gid, resolution):
    new_nodes = (1.4, 1.6, 1.8, 2.0)
    variants = {
        "wide_flat": list(flat),
        "wide_held": list(calibrated),
        "wide_linear": list(calibrated),
    }
    offsets = [
        [cal[j] - cut[j] for j in range(len(SITES))]
        for cal, cut in ((calibrated[0], flat[0]), (calibrated[-1], flat[-1]))
    ]
    for ratio in new_nodes:
        path = work / f"wide_{ratio}.json"
        path.write_text(json.dumps(outputs(ratio)[0]))
        widths = candidate_geodesics(
            path, work / f"wide_mesh_{ratio}", gid.split("__")[-1], resolution, SITES
        )
        values = [widths[s] for s in SITES]
        if None in values:
            raise ValueError("Unmeasurable candidate in the legal range")
        variants["wide_flat"].append(values)
        variants["wide_held"].append(
            [v + hi for v, hi in zip(values, offsets[1], strict=True)]
        )
        variants["wide_linear"].append(
            [
                v + lo + (hi - lo) * (ratio - 1) / 0.2
                for v, lo, hi in zip(values, *offsets, strict=True)
            ]
        )
    return (*nodes, *new_nodes), variants


def plain_material_shift(a, gid, folder, work):
    from diagnose_native_gather_drape import simulation_settings
    from test_released_sleeve_area import mesh_from
    from test_transverse_sleeve_histories import draped_marks

    sid = folder.name
    plain = a.root / "references" / sid / "plain"
    cut = plain / (sid + "_specification.json")
    matched = a.root / "three_action_native" / sid
    refcfg = simulation_settings(a.config)
    release = simulation_settings(
        folder.parent / "dataset_properties_default_body.yaml"
    )
    refcfg["material"]["garment_edge_ke"] = release["material"]["garment_edge_ke"]
    if refcfg != release or simulation_settings(matched / "material.yaml") != release:
        raise ValueError("A solver setting besides bending differs from the release")
    mesh = mesh_from(cut, work / "material_mesh", sid, a.res)
    pat = load_garmentcode(read(cut))
    means = []
    quality = []
    for path, cfg, native in (
        (plain, a.config, True),
        (matched / "plain_target", matched / "material.yaml", False),
    ):
        widths = []
        for j in (0, 1):
            record = read(path / str(j) / "result.json")
            proto = record["protocol"]
            row = record["drape"]
            if (
                proto["spec_sha256" if native else "spec"] != digest(cut)
                or proto["config_sha256" if native else "config"] != digest(cfg)
                or proto["repeat"] != j
            ):
                raise ValueError(
                    "Material control is not the same cut, config and repeat"
                )
            marks = draped_marks(mesh, pat, Path(row["final_mesh"]), sid, SITES, True)
            widths.append([marks[s]["geo_surface"] for s in SITES])
            quality.append(
                f"{int(row['static'])}/{row['self_collisions']}/{row['body_collisions']}"
            )
        means.append([(a + b) / 2 for a, b in zip(*widths, strict=True)])
    return [b - a for a, b in zip(*means, strict=True)], "|".join(quality)


def evaluate(a, gid, bank, rank, work):
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    design = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
        "design"
    ]
    if design["left"]["enable_asym"]["v"]:
        raise ValueError("Registration requires symmetric sleeves")
    truth = float(design["sleeve"]["connect_ruffle"]["v"])
    actual = load_garmentcode(read(folder / (sid + "_specification.json")))
    next_target = load_garmentcode(native_spec(gid, folder, None, multiplier=1.1))
    outputs, _ = file_functions(a, gid)
    nodes, calibrated, flat = extend(a, bank, outputs, work, gid)
    archive = {}
    variants = {}
    material_shift = []
    material_status = ""
    wide_nodes = ()
    if a.extend_from:
        if design["sleeve"]["connect_ruffle"]["range"] != [1, 2]:
            raise ValueError("Changed declared fullness range")
        archive = {
            row["method"]: row
            for row in table(a.extend_from)
            if row["cohort"] == a.cohort
            and int(row["rank"]) == rank
            and float(row["truth"]) == truth
        }
        if (
            set(archive) != {"flat", "calibrated", "five", "keep", "supplied"}
            or len({r["readings"] for r in archive.values()}) != 1
        ):
            raise ValueError("Missing archived target readings")
        readings = [
            float(v) if v else None for v in archive["flat"]["readings"].split("|")
        ]
        if len(readings) != len(SITES):
            raise ValueError("Incomplete profile")
        wide_nodes, variants = extended_profiles(
            nodes, flat, calibrated, outputs, work, gid, a.res
        )
    else:
        marks = observed_lines(work, folder, sid, actual, SITES, True)
        raw = [marks[s]["geo_surface"] for s in SITES]
        readings = [rounded(v, 5) if v is not None else None for v in raw]

    if a.material_plain:
        material_shift, material_status = plain_material_shift(a, gid, folder, work)
        variants["wide_material"] = [
            [v + d for v, d in zip(profile, material_shift, strict=True)]
            for profile in variants["wide_linear"]
        ]

    @lru_cache(None)
    def grade(value):
        if value is None:
            return 0, 0
        return tuple(
            int(
                measure(spec, target, 1)["cap_and_joins"]
                and contour_bounds(load_garmentcode(spec), target)["within"]
            )
            for spec, target in zip(outputs(value), (actual, next_target), strict=True)
        )

    for method, profile in (
        ("flat", flat),
        ("calibrated", calibrated),
        ("five", calibrated),
        ("keep", None),
        ("supplied", None),
        *variants.items(),
    ):
        alarm = None
        if method == "keep":
            choice = 1.2
        elif method == "supplied":
            choice = truth
        elif None in readings:
            choice = None
        elif method == "five":
            i, _ = closest(readings, profile[1:-1], False)
            choice = nodes[i + 1] if i is not None else None
        else:
            domain = wide_nodes if method in variants else nodes
            choice = project(readings, domain, profile)
            alarm = points_outside(choice, readings, domain, profile)
        rep, edit = grade(choice)
        if method in archive:
            old = archive[method]
            saved = float(old["choice"]) if old["choice"] else None
            if choice != saved or (rep, edit) != (int(old["repair"]), int(old["edit"])):
                raise ValueError("Old restricted-domain action changed")
        yield dict(
            cohort=a.cohort,
            rank=rank,
            truth=truth,
            in_range=int(nodes[0] <= truth <= nodes[-1]),
            method=method,
            **(
                {
                    "material_shift_mm": "|".join(map(str, material_shift))
                    if method == "wide_material"
                    else "",
                    "anchor_status": material_status
                    if method == "wide_material"
                    else "",
                }
                if a.material_plain
                else {}
            ),
            choice=choice,
            outward=int(alarm) if alarm is not None else None,
            readings="|".join(str(v) if v is not None else "" for v in readings),
            repair=rep,
            edit=edit,
            joint=rep * edit,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "dataset", "config", "reports", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--cohort", choices=("original", "replication"), required=True)
    p.add_argument(
        "--extend-from",
        type=Path,
        help="Previously recorded target readings and limited-range decisions for this cohort",
    )
    p.add_argument(
        "--material-plain",
        action="store_true",
        help="Transfer same-cut matched bending corrections across the profile",
    )
    a = p.parse_args()
    if a.material_plain and (not a.extend_from or a.cohort != "original"):
        p.error(
            "Matched plain controls require the original four-design cohort and the archived readings"
        )
    a.references = a.root / "references"
    a.fields = a.root / (
        "field_interior_replay"
        if a.cohort == "original"
        else "midpoint_replication/fields"
    )
    cfg = read(a.fields / "protocol.json")
    if (
        cfg["config"] != digest(a.config)
        or len(set(cfg["cases"])) != 4
        or cfg["ratios"] != [1.05, 1.1, 1.15]
    ):
        raise ValueError("Different roster or simulation configuration")
    a.res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    bank = table(a.reports / f"cap_site_bank_{a.cohort}.csv")
    result = []
    for rank, gid in enumerate(cfg["cases"], 1):
        with TemporaryDirectory(dir=a.output.parent) as td:
            result.extend(
                evaluate(
                    a, gid, [r for r in bank if int(r["rank"]) == rank], rank, Path(td)
                )
            )
    if len(result) != (36 if a.material_plain else 32 if a.extend_from else 20):
        raise ValueError("Incomplete released comparison")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, result[0])
        w.writeheader()
        w.writerows(result)

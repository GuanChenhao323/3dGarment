"""Read one rounded material seam on disjoint released garments with natural fullness."""

import argparse
import csv
import json
import shutil
from functools import lru_cache
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from assemble_routed_seam_memory import assemble
from bound_pattern_contour_distance import contour_bounds
from calibrate_connected_sleeve_tape import connected_lengths
from calibrate_full_sleeve_edges import ordered_curves
from check_cap_reach_on_repair import score
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from probe_cap_anchor_ambiguity import max_difference
from score_released_routed_seams import release_curves
from test_draped_underarm_tape import infer, locate, outer_key, underarm_key
from test_three_sleeve_actions import measure

from sewable.core.pattern import load_garmentcode


def fit_biases(scores):
    result = {}
    for seam in ("underarm", "outer"):
        with (scores / (seam + "_tape.csv")).open() as f:
            rows = [
                r
                for r in csv.DictReader(f)
                if float(r["ratio"]) == 1.0 and int(r["repeat"]) == 0
            ]
        if len({(r["cohort"], r["design"]) for r in rows}) != 8 or len(rows) != 8:
            raise ValueError("Expected eight calibration designs")
        result[seam] = [
            median(
                float(r[f"draped_{end}_mm"]) - float(r[f"flat_{end}_mm"]) for r in rows
            )
            for end in ("low", "high")
        ]
    return result


def full_biases(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    result = {"underarm": [], "outer": []}
    for seam, offsets in result.items():
        for end in ("low", "high"):
            groups = {}
            for r in rows:
                if r["seam"] == seam and r["end"] == end:
                    groups.setdefault((r["cohort"], r["design"]), {})[r["repeat"]] = (
                        float(r["draped_mm"]) - float(r["flat_mm"])
                    )
            if len(groups) != 8 or any(set(g) != {"0", "1"} for g in groups.values()):
                raise ValueError("Incomplete full-edge calibration")
            offsets.append(median(mean(g.values()) for g in groups.values()))
    return result


def paired_estimates(pairs, readings, selected):
    single = infer(readings[selected], *pairs[selected])
    result = {
        "single": single,
        "least_squares": None,
        "shared_offset": None,
        "shared_scale": None,
    }
    if None in readings.values():
        return result
    ends = np.array([pairs[k] for k in ("underarm", "outer")], dtype=float)
    obs = np.array([readings[k] for k in ("underarm", "outer")], dtype=float)
    delta = ends[:, 1] - ends[:, 0]
    slope = delta @ delta
    if slope > 1e-12:
        result["least_squares"] = 1 + 0.2 * np.clip(
            delta @ (obs - ends[:, 0]) / slope, 0, 1
        )
    result["shared_offset"] = infer(obs[0] - obs[1], *(ends[0] - ends[1]))
    if min(*ends[1], obs[1]) <= 0:
        return result
    low, high = ends[0] / ends[1]
    if abs(high - low) <= 1e-12:
        return result
    quotient = np.clip(obs[0] / obs[1], min(low, high), max(low, high))
    # Both predicted lengths are affine in fullness; solve their ratio for fullness.
    fraction = (quotient * ends[1, 0] - ends[0, 0]) / (delta[0] - quotient * delta[1])
    result["shared_scale"] = 1 + 0.2 * np.clip(fraction, 0, 1)
    return result


def case(a, gid, folder, rank, truth, bias, tmp, *, libraries=None):
    sid = folder.name
    src = folder / (sid + "_specification.json")
    actual = read(src)
    destination = tmp / src.name
    shutil.copyfile(src, destination)
    config = yaml.safe_load(
        (folder.parent / "dataset_properties_default_body.yaml").read_text()
    )
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    incoming = native_spec(gid, folder, 1.2)
    receipt = tmp / "received.json"
    receipt.write_text(json.dumps(incoming))
    lower = underarm_key(incoming, arm)
    roles = {"underarm": lower, "outer": outer_key(incoming, lower)}
    ids = {s: locate(actual, k) for s, k in roles.items()}
    res = config["sim"]["config"]["resolution_scale"]
    if a.material_calibration:
        panel_curves = ordered_curves(destination, res, roles)
        lines = {ids[s]: curve for s, curve in panel_curves.items()}
    else:
        _, lines = assemble(destination, res)
    curves, miss = release_curves(
        folder, sid, {i: lines[i] for i in ids.values() if i in lines}
    )
    targets = (
        load_garmentcode(actual),
        load_garmentcode(native_spec(gid, folder, truth * 1.1)),
    )
    authored_replay = native_spec(gid, folder, truth)
    mismatch = max_difference(targets[0], load_garmentcode(authored_replay))

    @lru_cache(None)
    def write(r):
        first = tmp / ("cut_" + float(r).hex() + ".json")
        if abs(r - 1.2) < 1e-12:
            shutil.copyfile(receipt, first)
        else:
            edit_file(receipt, first, arm, r, absolute=True)
        return first

    @lru_cache(None)
    def grade(r):
        if r is None:
            return None, None, 0, 0
        first = write(r)
        second = tmp / ("edit_" + float(r).hex() + ".json")
        edit_file(first, second, arm, 1.1)
        cuts = [read(first), read(second)]
        g, h = (score(c, t) for c, t in zip(cuts, targets, strict=True))
        spatial = None
        if a.audit_rounding or a.paired_reference:
            spatial = int(
                all(
                    measure(c, t, 1.0)["cap_and_joins"]
                    and contour_bounds(load_garmentcode(c), t)["within"]
                    for c, t in zip(cuts, targets, strict=True)
                )
            )
        return g[0], h[0], int(g[1] and h[1]), spatial

    ends = [connected_lengths(read(write(r)), roles) for r in (1.0, 1.2)]
    if a.decompose:
        archived = connected_lengths(actual, roles)
        redrafted = connected_lengths(authored_replay, roles)
        edited = connected_lengths(read(write(truth)), roles)
    measurements = {}
    for seam, index in ids.items():
        length = (
            float(np.linalg.norm(np.diff(curves[index], axis=0), axis=1).sum())
            if index in curves
            else None
        )
        measurements[seam] = (
            length,
            "" if length is not None else miss.get(index, "missing_rest_curve"),
        )
    controls = [grade(r)[2] for r in (1.0, 1.1, 1.2, truth)]
    if libraries is None:
        libraries = {"flat": None, "transferred": bias}
    for method, offsets in libraries.items():
        pairs = {
            s: [
                v[s] + (offsets[s][i] if offsets is not None else 0.0)
                for i, v in enumerate(ends)
            ]
            for s in roles
        }
        selected = max(roles, key=lambda s: abs(pairs[s][1] - pairs[s][0]))
        if a.paired_reference:
            for precision in ("5mm", "unrounded"):
                readings = {s: v for s, (v, _) in measurements.items()}
                if precision == "5mm":
                    readings = {
                        s: None if v is None else 5 * int(np.floor(v / 5 + 0.5))
                        for s, v in readings.items()
                    }
                for decoder, val in paired_estimates(pairs, readings, selected).items():
                    first, second, joint, spatial = grade(val)
                    yield {
                        "rank": rank,
                        "ratio": truth,
                        "calibration": method,
                        "precision": precision,
                        "decoder": decoder,
                        "selected": selected,
                        "underarm_mm": readings["underarm"],
                        "outer_mm": readings["outer"],
                        "missing_underarm": measurements["underarm"][1],
                        "missing_outer": measurements["outer"][1],
                        "choice": val,
                        "repair_mm": first,
                        "edit_mm": second,
                        "joint": joint,
                        "spatial_joint": spatial,
                        "keep_spatial": grade(1.2)[3],
                        "supplied_spatial": grade(truth)[3],
                    }
            continue
        for seam, (length, reason) in measurements.items():
            reading = None if length is None else 5 * int(np.floor(length / 5 + 0.5))
            value = infer(reading, *pairs[seam])
            first, second, joint, spatial = grade(value)
            row = {
                "rank": rank,
                "ratio": truth,
                "draft_error_mm": mismatch,
                "method": method,
                "seam": seam,
                "selected": int(seam == selected),
                "low_mm": pairs[seam][0],
                "high_mm": pairs[seam][1],
                "reading_mm": reading,
                "registration_failure": reason,
                "choice": value,
                "repair_error_mm": first,
                "edit_error_mm": second,
                "joint": joint,
                "plain_joint": controls[0],
                "constant_joint": controls[1],
                "keep_joint": controls[2],
                "supplied_joint": controls[3],
            }
            if a.audit_rounding:
                exact = infer(length, *pairs[seam])
                exact_grade = grade(exact)
                row.update(
                    unrounded_mm=length,
                    unrounded_choice=exact,
                    unrounded_joint=exact_grade[2],
                    rounded_spatial_joint=spatial,
                    unrounded_spatial_joint=exact_grade[3],
                    keep_spatial=grade(1.2)[3],
                    supplied_spatial=grade(truth)[3],
                )
            if a.decompose and length is not None:
                weight = (truth - 1.0) / 0.2
                flat = (1 - weight) * ends[0][seam] + weight * ends[1][seam]
                prediction = (1 - weight) * pairs[seam][0] + weight * pairs[seam][1]
                rest_curve = lines[ids[seam]]
                rest = float(np.linalg.norm(np.diff(rest_curve, axis=0), axis=1).sum())
                terms = {
                    "interpolation_mm": edited[seam] - flat,
                    "editor_mm": redrafted[seam] - edited[seam],
                    "redraft_mm": archived[seam] - redrafted[seam],
                    "assembly_mm": rest - archived[seam],
                    "gravity_mm": length - rest,
                    "minus_calibration_mm": flat - prediction,
                }
                residual = length - prediction
                if abs(sum(terms.values()) - residual) > 1e-7:
                    raise ValueError("Signed seam-length budget does not close")
                row.update(
                    **terms,
                    observed_minus_predicted_mm=residual,
                    archived_flat_mm=archived[seam],
                    rest_mm=rest,
                    draped_mm=length,
                    knots=len(rest_curve),
                )
            yield row


def run(a):
    registry = read(a.registry)
    unused = registry["cases"]
    expected_size = 18
    if a.transverse_control:
        if (
            registry["rank_range"] != [513, 640]
            or not a.material_calibration
            or not a.audit_rounding
        ):
            raise ValueError(
                "Expected the full-edge control on the third transverse cohort"
            )
        expected_size = 20
    if (
        len(unused) != expected_size
        or len(set(unused)) != expected_size
        or set(unused).intersection(read(a.images))
    ):
        raise ValueError("Changed disjoint roster")
    bias = (
        full_biases(a.material_calibration)
        if a.material_calibration
        else fit_biases(a.scores)
    )
    if a.paired_reference:
        previous = read(a.paired_reference)
        if (
            registry["rank_range"] != [1281, 1408]
            or previous["rank_range"] != [1153, 1280]
            or set(previous["cases"]).intersection(unused)
        ):
            raise ValueError("Expected the next disjoint registered block")
    for rank, gid in enumerate(unused, 1):
        folder = a.dataset.joinpath(*gid.split("__"))
        sid = folder.name
        design = folder / (sid + "_design_params.yaml")
        source = registry["native"][gid]
        if (
            digest(design) != source["design_hash"]
            or digest(folder / (sid + "_specification.json")) != source["spec_hash"]
        ):
            raise ValueError("Released design changed")
        truth = float(
            yaml.safe_load(design.read_text())["design"]["sleeve"]["connect_ruffle"][
                "v"
            ]
        )
        if 1.0 <= truth <= 1.2:
            with TemporaryDirectory(dir=a.out.parent) as t:
                yield from case(a, gid, folder, rank, truth, bias, Path(t))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("registry", "images", "dataset", "scores", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--audit-rounding", action="store_true")
    p.add_argument("--transverse-control", action="store_true")
    p.add_argument("--decompose", action="store_true")
    p.add_argument(
        "--material-calibration",
        type=Path,
        help="Full panel-edge readings of the eight calibration designs",
    )
    p.add_argument(
        "--paired-reference",
        type=Path,
        help="Earlier registration, for the two-seam replication on the next block",
    )
    a = p.parse_args()
    rows = list(run(a))
    if a.paired_reference:
        if not rows or len(rows) != 16 * len({r["rank"] for r in rows}):
            raise ValueError("Incomplete paired-seam design")
    elif a.transverse_control:
        if not rows or len(rows) != 4 * len({r["rank"] for r in rows}):
            raise ValueError("Incomplete longitudinal comparison")
    elif len(rows) != 28:
        raise ValueError("Expected seven natural coefficients")
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)

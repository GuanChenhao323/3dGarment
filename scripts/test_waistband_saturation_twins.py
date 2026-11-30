"""Compare indistinguishable upper-band widths on opposite sides of the next grade."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from score_repair_geometry import samples
from sewable.core.pattern import load_garmentcode
from test_frozen_seam_memory import sha
from test_waistband_height_edits import BANDS, draft, fit_edit, skirt_sides


def widths(spec):
    unit = 1000 / spec["properties"]["units_in_meter"]
    result = []
    for name in sorted(BANDS):
        xy = np.asarray(spec["pattern"]["panels"][name]["vertices"])
        result.append(unit * np.ptp(xy[np.argsort(xy[:, 1])[-2:], 0]))
    return np.array(result)


def faults(spec, body=None):
    yield "clean", spec
    sides = skirt_sides(spec)
    if sides and len({(p, i) for p, i, _ in sides}) == 4:
        for count in (1, 4):
            modified = deepcopy(spec)
            for name, i, _ in sides[:count]:
                # Move the hip landmark 6 mm toward the waist on the front-depth scale.
                cm = 6 * spec["properties"]["units_in_meter"] / 1000
                modified["pattern"]["panels"][name]["vertices"][i][1] += cm * (
                    1.05 if name == "skirt_back" else 1
                )
            yield ("one_side" if count == 1 else "four_sides"), modified
        if body is None:
            return
        pattern = load_garmentcode(spec)
        outer = {}
        for name, partner in (
            ("skirt_front", "skirt_back"),
            ("skirt_back", "skirt_front"),
        ):
            panel = pattern.panels[name]
            waist = set()
            side = set()
            for st in pattern.stitches:
                for a, b in ((st.a, st.b), (st.b, st.a)):
                    if a[0] != name:
                        continue
                    if b[0] in BANDS:
                        waist.update(panel.endpoints[a[1]])
                    if b[0] == partner:
                        side.update(panel.endpoints[a[1]])
            outer[name] = sorted(waist & side, key=lambda i: panel.vertices[i, 0])
        if any(len(v) != 2 for v in outer.values()):
            return
        for label, source in (("opening", spec), ("sides_opening", modified)):
            stretched = deepcopy(source)
            for name, indices in outer.items():
                hip = body["hip_back_width"]
                waist = body["waist_back_width"]
                if name == "skirt_front":
                    hip, waist = body["hips"] - hip, body["waist"] - waist
                shift = (
                    3
                    * (hip - waist)
                    / body["hips_line"]
                    * spec["properties"]["units_in_meter"]
                    / 1000
                )
                for i, sign in zip(indices, (-1, 1)):
                    stretched["pattern"]["panels"][name]["vertices"][i][0] += (
                        sign * shift
                    )
            yield label, stretched
        dart_cut = deepcopy(spec)
        changed = 0
        unit = 1000 / spec["properties"]["units_in_meter"]
        for name in ("skirt_front", "skirt_back"):
            panel = pattern.panels[name]
            found = []
            for stitch in pattern.stitches:
                (left, i), (right, j) = stitch.a, stitch.b
                if left != name or right != name:
                    continue
                a, b = set(panel.endpoints[i]), set(panel.endpoints[j])
                if (
                    len(a & b) != 1
                    or panel.edges[i].kind != "line"
                    or panel.edges[j].kind != "line"
                ):
                    continue
                (tip,) = a & b
                mouth = sorted(a ^ b)
                found.append((panel.edges[i].length(), tip, mouth))
            coeffs = (0.8, 0.8) if name == "skirt_front" else (0.81, 0.81, 0.9, 0.9)
            if len(found) != len(coeffs):
                continue
            for (length, tip, mouth), coeff in zip(sorted(found), coeffs):
                ends = panel.vertices[mouth]
                center = ends.mean(axis=0)
                normal = panel.vertices[tip] - center
                half = np.linalg.norm(ends[1] - ends[0]) / 2
                new_leg = length - 6 * coeff
                if new_leg <= half or np.linalg.norm(normal) == 0:
                    raise ValueError("Invalid perturbed dart triangle")
                new = center + normal / np.linalg.norm(normal) * np.sqrt(
                    new_leg**2 - half**2
                )
                dart_cut["pattern"]["panels"][name]["vertices"][tip] = (
                    new / unit
                ).tolist()
                changed += 1
        if changed:
            yield "darts", dart_cut


def change_split_positions(cut, alternate):
    modified = deepcopy(cut)
    for name in sorted(BANDS):
        p = modified["pattern"]["panels"][name]
        q = alternate["pattern"]["panels"][name]
        ordered = []
        for panel in (p, q):
            xy = np.asarray(panel["vertices"])
            ids = np.flatnonzero(abs(xy[:, 1] - xy[:, 1].min()) < 1e-6)
            ordered.append(ids[np.argsort(xy[ids, 0])])
        left, right = ordered
        if len(left) != len(right):
            return None
        xx = np.asarray(q["vertices"])[right, 0]
        xx = (xx - xx[0]) / (xx[-1] - xx[0])
        start = p["vertices"][left[0]][0]
        span = p["vertices"][left[-1]][0] - start
        for i, fraction in zip(left[1:-1], xx[1:-1]):
            p["vertices"][i][0] = start + span * fraction
    return modified


def grade(actual, goal):
    a, b = map(load_garmentcode, (actual, goal))

    def joins(pattern):
        return sorted((tuple(sorted((st.a, st.b))), st.flip) for st in pattern.stitches)

    if set(a.panels) != set(b.panels) or joins(a) != joins(b):
        raise ValueError("Unmatched target topology")
    for name in a.panels:
        if a.panels[name].endpoints != b.panels[name].endpoints:
            raise ValueError("Changed panel correspondence")
        rotation = np.subtract(
            actual["pattern"]["panels"][name]["rotation"],
            goal["pattern"]["panels"][name]["rotation"],
        )
        if np.max(abs((rotation + 180) % 360 - 180)) > 1e-8:
            raise ValueError("Unexpected panel rotation")
    outline = np.linalg.norm(samples(a) - samples(b), axis=1)
    width = float(np.max(abs(widths(actual) - widths(goal))))
    placement = (
        max(
            float(
                np.linalg.norm(
                    np.subtract(
                        p["translation"], goal["pattern"]["panels"][n]["translation"]
                    )
                )
            )
            for n, p in actual["pattern"]["panels"].items()
        )
        * 1000
        / goal["properties"]["units_in_meter"]
    )
    return dict(
        band_mm=width,
        outline_mm=float(outline.mean()),
        placement_mm=placement,
        band_exact=int(width < 1e-5),
        whole_exact=int(max(width, outline.max(), placement) < 1e-5),
    )


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.roster / "protocol.json").read_text())
    if sha(args.roster / "clean.jsonl") != manifest["subsets"]["clean"]:
        raise ValueError("Roster digest mismatch")
    totals = defaultdict(list)
    counts = Counter()
    with (
        (args.roster / "clean.jsonl").open() as records,
        (args.out / "cases.jsonl").open("x", buffering=1) as cases,
    ):
        for rid, line in zip(manifest["ids"], records, strict=True):
            row = json.loads(line)
            if row["id"] != rid:
                raise ValueError("Roster order changed")
            if not {"skirt_front", "skirt_back"} <= {
                p["name"] for p in json.loads(row["geometry_text"])["panels"]
            }:
                continue
            batch, shape, sid = rid.split(":")[0].split("__")
            directory = args.dataset / batch / shape / sid
            design = yaml.safe_load(
                (directory / (sid + "_design_params.yaml")).read_text()
            )["design"]
            if design["meta"]["bottom"]["v"] != "PencilSkirt":
                continue
            counts["donors"] += 1
            design["meta"]["upper"]["v"] = None
            design["meta"]["wb"]["v"] = "StraightWB"
            design["waistband"]["width"]["v"] = 0.4
            for avatar in ("default_body", "random_body"):
                body_file = (
                    args.dataset
                    / batch
                    / avatar
                    / sid
                    / (sid + "_body_measurements.yaml")
                )
                if not body_file.exists():
                    counts["missing_body"] += 1
                    continue
                body = BodyParameters(str(body_file))
                hips = 10 * body["hips_line"]
                if not all(
                    design["pencil-skirt"]["rise"]["range"][0]
                    <= 0.6 + margin / hips
                    <= design["pencil-skirt"]["rise"]["range"][1]
                    for margin in (2, 14)
                ):
                    counts["illegal_rise"] += 1
                    continue
                if not all(
                    design["waistband"]["width"]["range"][0]
                    <= 0.4 + d / hips
                    <= design["waistband"]["width"]["range"][1]
                    for d in (-10, 10)
                ):
                    counts["illegal_height"] += 1
                    continue
                cuts = {}
                targets = {}
                rows = []
                for margin in (2, 14):
                    design["pencil-skirt"]["rise"]["v"] = 0.6 + margin / hips
                    cuts[margin] = draft(design, body, sid, 0)
                    for d in (-10, 10):
                        targets[margin, d] = draft(design, body, sid, d)
                if np.max(abs(widths(cuts[2]) - widths(cuts[14]))) > 1e-6:
                    raise ValueError("Matched upper waistband widths differ")
                counts["matched_" + avatar] += 1
                for margin, cut in cuts.items():
                    receipts = list(
                        faults(cut, body if args.independent or args.splits else None)
                    )
                    if args.splits:
                        # Swap split positions with the opposite history; preserve corners and incidences.
                        swapped = change_split_positions(cut, cuts[16 - margin])
                        if swapped is not None:
                            receipts.append(("swapped_splits", swapped))
                    for fault, receipt in receipts:
                        for delta in (-10, 10):
                            arms = (
                                (
                                    "band",
                                    "three",
                                    "opening",
                                    "darts",
                                    "mean",
                                    "median",
                                    "consensus",
                                )
                                if args.independent
                                else ("band", "four", "three")
                            )
                            if args.splits:
                                arms = ("band", "splits", "median", "consensus")
                            for arm in arms:
                                action = fit_edit(
                                    receipt,
                                    delta,
                                    body,
                                    use_skirt=arm != "band",
                                    allow_one_outlier=arm == "three",
                                    depth_evidence=arm
                                    if arm
                                    in (
                                        "opening",
                                        "darts",
                                        "mean",
                                        "median",
                                        "consensus",
                                        "splits",
                                    )
                                    else None,
                                )
                                result = grade(action, targets[margin, delta])
                                result.update(
                                    avatar=avatar,
                                    margin_mm=margin,
                                    fault=fault,
                                    delta_mm=delta,
                                    arm=arm,
                                )
                                rows.append(result)
                                totals[(avatar, margin, fault, delta, arm)].append(
                                    result
                                )
                cases.write(
                    json.dumps(
                        dict(
                            id=rid,
                            avatar=avatar,
                            body_sha256=sha(body_file),
                            rows=rows,
                            target_separation_mm=float(
                                max(
                                    abs(
                                        widths(targets[2, -10])
                                        - widths(targets[14, -10])
                                    )
                                )
                            ),
                        )
                    )
                    + "\n"
                )
    rows = []
    for (avatar, margin, fault, delta, arm), vs in totals.items():
        rows.append(
            dict(
                avatar=avatar,
                margin_mm=margin,
                fault=fault,
                delta_mm=delta,
                arm=arm,
                designs=len(vs),
                band_exact=sum(r["band_exact"] for r in vs),
                band_within_point_one_mm=sum(r["band_mm"] <= 0.1 for r in vs),
                band_within_three_mm=sum(r["band_mm"] <= 3 for r in vs),
                whole_exact=sum(r["whole_exact"] for r in vs),
                band_mm=np.mean([r["band_mm"] for r in vs]),
                outline_mm=np.mean([r["outline_mm"] for r in vs]),
            )
        )
    with (args.out / "aggregate.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "protocol.json").write_text(
        json.dumps(
            dict(
                counts=counts,
                roster=sha(args.roster / "protocol.json"),
                script=sha(Path(__file__)),
                editor=sha(Path(__file__).with_name("test_waistband_height_edits.py")),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--independent", action="store_true")
    cli.add_argument("--splits", action="store_true")
    for name in ("roster", "dataset", "out"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())

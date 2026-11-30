"""Change the height of a received straight band and grade against independent redrafts."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from assets.garment_programs.meta_garment import MetaGarment
from attribute_repair_support import valid_seams
from check_native_edit_alternatives import frozen_geometry
from infer_shared_construction_factors import oriented_lengths
from measure_secondary_gather_edit import decode
from native_routing_edits import changed_geometry, test_receipt
from repair_rectangular_panels import repair, save_panel_marks
from score_repair_geometry import samples
from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import text_to_pattern
from sewable.harvest.reinstantiate import _plain
from test_frozen_seam_memory import evaluate_view, parsed, read_view, sha, write_records

BANDS = {"wb_front", "wb_back"}
PANELS = BANDS | {"skirt_front", "skirt_back"}


def edit(spec, delta_mm):
    out = deepcopy(spec)
    distance = delta_mm * spec["properties"]["units_in_meter"] / 1000
    for name, panel in out["pattern"]["panels"].items():
        panel["translation"][1] -= distance
        if name in BANDS:
            ys = [v[1] for v in panel["vertices"]]
            top = np.argsort(ys)[-2:]
            for i in top:
                panel["vertices"][i][1] += distance
    return out


def skirt_sides(spec):
    """Find the four hip-line endpoints and their waist-to-hip depths in millimetres."""
    pattern = load_garmentcode(spec)
    if not {"skirt_front", "skirt_back"} <= pattern.panels.keys():
        return None
    depths = []
    for name, partner, scale in (
        ("skirt_front", "skirt_back", 1.0),
        ("skirt_back", "skirt_front", 1.05),
    ):
        panel = pattern.panels[name]
        waist = set()
        sides = set()
        for stitch in pattern.stitches:
            for (p, i), (q, _) in ((stitch.a, stitch.b), (stitch.b, stitch.a)):
                if p == name:
                    if q in BANDS:
                        waist.update(panel.endpoints[i])
                    elif q == partner:
                        sides.add(i)
        local = []
        for i in sorted(sides):
            a, b = panel.endpoints[i]
            if panel.edges[i].kind != "quadratic" or (a in waist) == (b in waist):
                continue
            top, bottom = (a, b) if a in waist else (b, a)
            local.append(
                (
                    name,
                    bottom,
                    (panel.vertices[top, 1] - panel.vertices[bottom, 1]) / scale,
                )
            )
        if len(local) != 2:
            return None
        depths.extend(local)
    return depths


def skirt_level(spec, body, allow_one_outlier=False):
    sides = skirt_sides(spec)
    if sides is None:
        return None
    depths = sorted(s[2] for s in sides)
    if allow_one_outlier and np.ptp(depths) > 1:
        compatible = [d for d in (depths[:-1], depths[1:]) if np.ptp(d) <= 1]
        if len(compatible) == 1:
            depths = compatible[0]
    if min(depths) <= 0 or np.ptp(depths) > 1:
        return None
    pattern = load_garmentcode(spec)
    band_heights = [np.ptp(pattern.panels[n].vertices[:, 1]) for n in BANDS]
    return (np.median(depths) + np.median(band_heights)) / (10 * body["hips_line"])


def opening_and_dart_depths(pattern, body):
    opening = 0.0
    darts = {"skirt_front": [], "skirt_back": []}
    for stitch in pattern.stitches:
        a, b = stitch.a, stitch.b
        for side, other in ((a, b), (b, a)):
            if side[0] in darts and other[0] in BANDS:
                opening += pattern.edge(side).length()
        name = a[0]
        if name not in darts or b[0] != name:
            continue
        panel = pattern.panels[name]
        ea, eb = panel.edges[a[1]], panel.edges[b[1]]
        if (
            ea.kind == eb.kind == "line"
            and len(set(panel.endpoints[a[1]]) & set(panel.endpoints[b[1]])) == 1
            and abs(ea.length() - eb.length()) <= 1
        ):
            darts[name].append((ea.length() + eb.length()) / 2)
    span = body["hips"] - body["waist"]
    from_opening = (
        body["hips_line"] * (10 * body["hips"] - opening) / span
        if span > 0 and opening > 0
        else None
    )
    candidates = []
    for name, lengths in darts.items():
        if name == "skirt_front" and len(lengths) == 2:
            candidates.extend(x / 0.8 for x in lengths)
        elif name == "skirt_back" and len(lengths) == 4:
            candidates.extend(
                x / k for x, k in zip(sorted(lengths), (0.81, 0.81, 0.9, 0.9))
            )
    from_darts = (
        float(np.median(candidates)) if candidates and np.ptp(candidates) <= 1 else None
    )
    return from_opening, from_darts


def split_level(spec, body):
    """Invert the graded dart spacing recorded by the band's collinear lower vertices."""
    depths = []
    heights = []
    unit = 1000 / spec["properties"]["units_in_meter"]
    for name in sorted(BANDS):
        xy = np.asarray(spec["pattern"]["panels"][name]["vertices"]) * unit
        heights.append(np.ptp(xy[:, 1]))
        xs = np.sort(xy[abs(xy[:, 1] - np.min(xy[:, 1])) < 1e-5, 0])
        back = name == "wb_back"
        offsets = np.array([-1.25, -0.75, 0.75, 1.25] if back else [-1.0, 1.0])
        if len(xs) != 2 + len(offsets) or xs[-1] <= xs[0]:
            continue
        fractions = (xs[1:-1] - xs[0]) / (xs[-1] - xs[0]) - 0.5
        if np.any(offsets * fractions <= 0):
            continue
        half_spacing = body["bum_points" if back else "bust_points"] / 2
        opening = half_spacing * offsets / fractions
        hips, waist = body["hip_back_width"], body["waist_back_width"]
        if not back:
            hips, waist = body["hips"] - hips, body["waist"] - waist
        if hips <= waist:
            continue
        depths.extend(10 * body["hips_line"] * (hips - opening) / (hips - waist))
    if not depths or np.ptp(depths) > 1:
        return None
    hip = 10 * body["hips_line"]
    depth = np.median(depths)
    return (depth + np.median(heights)) / hip if 0 < depth <= hip + 1e-6 else None


def independent_level(spec, body, mode):
    if mode == "trousers":
        pattern = load_garmentcode(spec)
        depths = []
        for side, scale in (("f", 1.0), ("b", 1.1)):
            for leg, opposite in (("r", "l"), ("l", "r")):
                name, partner = (
                    "pant_" + side + "_" + leg,
                    "pant_" + side + "_" + opposite,
                )
                if name not in pattern.panels:
                    return None
                panel = pattern.panels[name]
                waist, crotch = set(), set()
                for stitch in pattern.stitches:
                    for (p, i), (q, _) in ((stitch.a, stitch.b), (stitch.b, stitch.a)):
                        if p == name and q in BANDS:
                            waist.update(panel.endpoints[i])
                        if p == name and q == partner and panel.edges[i].kind == "line":
                            crotch.add(i)
                edges = [
                    i
                    for i in crotch
                    if len(waist.intersection(panel.endpoints[i])) == 1
                ]
                if len(edges) != 1:
                    return None
                a, b = panel.endpoints[edges[0]]
                top, bottom = (a, b) if a in waist else (b, a)
                depths.append(
                    (panel.vertices[top, 1] - panel.vertices[bottom, 1])
                    / (0.55 * scale)
                )
        if min(depths) <= 0 or np.ptp(depths) > 1:
            return None
        h = np.median([np.ptp(pattern.panels[n].vertices[:, 1]) for n in BANDS])
        return (h + np.median(depths)) / (10 * body["hips_line"])
    if mode == "splits":
        return split_level(spec, body)
    if not skirt_sides(spec):
        return None
    pattern = load_garmentcode(spec)
    height = np.median([np.ptp(pattern.panels[n].vertices[:, 1]) for n in BANDS])
    hip = 10 * body["hips_line"]
    opening, darts = opening_and_dart_depths(pattern, body)
    if mode in ("opening", "darts"):
        selected = opening if mode == "opening" else darts
    else:
        side = skirt_level(spec, body, True)
        depths = sorted(
            v
            for v in (opening, darts, None if side is None else side * hip - height)
            if v is not None
        )
        if len(depths) < 2:
            return None
        if mode in ("mean", "median"):
            selected = np.mean(depths) if mode == "mean" else np.median(depths)
        elif np.ptp(depths) <= 1:
            selected = np.median(depths)
        else:
            pairs = [(x, y) for x, y in zip(depths, depths[1:]) if y - x <= 1]
            selected = np.mean(pairs[0]) if len(pairs) == 1 else None
    return (
        (selected + height) / hip
        if selected is not None and 0 < selected <= hip + 1e-6
        else None
    )


def fit_edit(
    spec,
    delta_mm,
    body,
    *,
    use_skirt=False,
    allow_one_outlier=False,
    depth_evidence=None,
):
    """Change band height along the fitted waist-to-hip profile visible in the cuts."""
    out = edit(spec, delta_mm)
    panels = spec["pattern"]["panels"]
    spans = {}
    for name in sorted(BANDS):
        vertices = np.asarray(panels[name]["vertices"], dtype=float)
        upper = np.argsort(vertices[:, 1])[-2:]
        spans[name] = float(np.ptp(vertices[upper, 0]))
    total = sum(spans.values())
    f0 = body["hip_back_width"] / body["hips"]
    f1 = body["waist_back_width"] / body["waist"]
    if abs(f1 - f0) < 1e-8 or min(spans.values()) <= 0:
        return out
    fraction = spans["wb_back"] / total
    level = float(np.clip((fraction - f0) / (f1 - f0), 0, 1))
    # At the waist the unobserved, unclamped rise is ambiguous. Hold circumference.
    unclamped = level
    if level >= 1 - 1e-8:
        if depth_evidence is not None and delta_mm < 0:
            unclamped = independent_level(spec, body, depth_evidence)
        else:
            unclamped = (
                skirt_level(spec, body, allow_one_outlier)
                if use_skirt and delta_mm < 0
                else None
            )
        if unclamped is None or unclamped < 1 - 1e-8:
            return out
    new_level = float(np.clip(unclamped + delta_mm / (10 * body["hips_line"]), 0, 1))
    if new_level == level:
        return out
    circumference = lambda u: body["hips"] + u * (body["waist"] - body["hips"])
    new_total = total * circumference(new_level) / circumference(level)
    new_back = new_total * (f0 + new_level * (f1 - f0))
    for name, width in (("wb_back", new_back), ("wb_front", new_total - new_back)):
        panel = out["pattern"]["panels"][name]
        for vertex in panel["vertices"]:
            vertex[0] *= width / spans[name]
        panel["translation"][0] -= (width - spans[name]) / 2
    return out


def draft(design, body, sid, delta):
    params = deepcopy(design)
    params["waistband"]["width"]["v"] += delta / (10 * body["hips_line"])
    seed = int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16)
    np.random.seed(seed)
    random.seed(seed)
    return _plain(MetaGarment(sid, body, params).assembly().spec)


def compare(actual, goal, encoded, graph):
    def stitches(spec):
        return sorted(
            json.dumps(s, sort_keys=True) for s in spec["pattern"]["stitches"]
        )

    if stitches(actual) != stitches(goal):
        raise ValueError("Stitch topology changed")
    a, b = [frozen_geometry(load_garmentcode(s), encoded) for s in (actual, goal)]
    err = np.linalg.norm(samples(a) - samples(b), axis=1)
    place = []
    scale = 1000 / goal["properties"]["units_in_meter"]
    for name in actual["pattern"]["panels"]:
        p, q = [s["pattern"]["panels"][name] for s in (actual, goal)]
        rotation_delta = (np.subtract(p["rotation"], q["rotation"]) + 180) % 360 - 180
        if not np.allclose(rotation_delta, 0, rtol=0, atol=1e-8):
            raise ValueError("Panel rotation changed")
        place.append(
            scale * np.linalg.norm(np.subtract(p["translation"], q["translation"]))
        )
    va, vb = [valid_seams(p, graph)[0] for p in (a, b)]
    return dict(
        mae=float(err.mean()),
        max_outline=float(err.max()),
        max_place=max(place),
        missing_seams=len(vb - va),
        exact=int(max(err.max(), max(place)) < 1e-5),
    )


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    totals = defaultdict(list)
    roster = Counter()
    with (args.out / "cases.jsonl").open("x", buffering=1) as cases:
        for view, base, cd, dd, n in (
            (
                "replication",
                args.root / "paired_replication128",
                "pred_clean",
                "pred_sparse",
                128,
            ),
            ("original", args.root, "clean", "sparse", 500),
        ):
            cm, cp = read_view(base / cd, n)
            dm, dp = read_view(base / dd, n)
            if any(
                cm[k] != dm[k]
                for k in ("ids", "revision", "adapter_sha256", "config_sha256")
            ):
                raise ValueError("Views differ")
            with (
                Path(cm["records"]).open() as clean,
                Path(dm["records"]).open() as damaged,
            ):
                for i, rid in enumerate(cm["ids"]):
                    cr, dr = json.loads(next(clean)), json.loads(next(damaged))
                    if cr["id"] != rid or dr["id"] != rid:
                        raise ValueError("Unmatched designs")
                    cg, dg = [json.loads(r["geometry_text"]) for r in (cr, dr)]
                    names = {p["name"] for p in cg["panels"]}
                    if not BANDS <= names or (not args.all_bottoms and names != PANELS):
                        continue
                    batch, shape, sid = rid.split(":")[0].split("__")
                    folder = args.dataset / batch / shape / sid
                    design = yaml.safe_load(
                        (folder / (sid + "_design_params.yaml")).read_text()
                    )["design"]
                    roster[(view, "panel_match")] += 1
                    wb, bottom, upper = [
                        design["meta"][k]["v"] for k in ("wb", "bottom", "upper")
                    ]
                    if wb != "StraightWB" or upper is not None or bottom is None:
                        continue
                    if not args.all_bottoms and bottom != "Skirt2":
                        continue
                    roster[(view, "family_match")] += 1
                    body = BodyParameters(
                        str(folder / (sid + "_body_measurements.yaml"))
                    )
                    width = design["waistband"]["width"]
                    if any(
                        not width["range"][0]
                        <= width["v"] + delta / (10 * body["hips_line"])
                        <= width["range"][1]
                        for delta in (-10, 10)
                    ):
                        roster[(view, "out_of_range")] += 1
                        continue
                    group = (
                        ("development" if i in (0, 4) else "other")
                        if view == "replication"
                        else view
                    )
                    spec = json.loads(
                        (folder / (sid + "_specification.json")).read_text()
                    )
                    base_draft = draft(design, body, sid, 0)
                    errors = {}
                    for source_kind, candidate, harvest in (
                        ("release", spec, False),
                        ("release_harvest", spec, True),
                        ("redraft", base_draft, False),
                        ("redraft_harvest", base_draft, True),
                    ):
                        precision = {}
                        try:
                            received = test_receipt(
                                candidate,
                                cr,
                                dr,
                                replay_harvest=harvest,
                                precision=precision,
                            )
                        except ValueError as exc:
                            errors[source_kind] = str(exc)
                            continue
                        spec = candidate
                        break
                    else:
                        roster[(view, "receipt_unmatched")] += 1
                        cases.write(
                            json.dumps(dict(id=rid, input_errors=errors)) + "\n"
                        )
                        continue
                    observed = text_to_pattern(
                        dp[i]["text"], geometry_text=dr["geometry_text"]
                    )[0]
                    rejected = bool(observed.meta["rejected"])
                    repaired = received
                    moves = []
                    if not rejected:
                        source = write_records(oriented_lengths(cg), parsed(cp[i]))
                        decisions = evaluate_view(
                            oriented_lengths(dg), parsed(dp[i]), source
                        )["geometry_mod"]
                        high = frozen_geometry(load_garmentcode(received), observed)
                        p, moves = repair(high, decisions, save_panel_marks(cg))
                        if moves:
                            repaired, _ = changed_geometry(received, p)
                    encoded, graph = decode(
                        cr["messages"][-1]["content"][0]["text"], cr["geometry_text"]
                    )
                    try:
                        zero = compare(spec, base_draft, encoded, graph)
                    except (ValueError, KeyError) as exc:
                        roster[(view, "source_incompatible")] += 1
                        cases.write(
                            json.dumps(dict(id=rid, source_incompatible=str(exc)))
                            + "\n"
                        )
                        continue
                    if not zero["exact"]:
                        roster[(view, "source_drift")] += 1
                        cases.write(json.dumps(dict(id=rid, source_drift=zero)) + "\n")
                        continue
                    result = dict(
                        id=rid,
                        group=group,
                        source_kind=source_kind,
                        harvest_precision=precision,
                        moves=moves,
                        identical=repaired == spec,
                        targets={},
                    )
                    try:
                        for delta in (-10, 10):
                            goal = draft(design, body, sid, delta)
                            result["targets"][delta] = {
                                arm: compare(edit(paper, delta), goal, encoded, graph)
                                for arm, paper in (
                                    ("clean_edit", spec),
                                    ("raw_edit", received),
                                    ("marked_edit", repaired),
                                )
                            }
                            if args.fit_profile:
                                for arm, paper in (
                                    ("clean_fit", spec),
                                    ("raw_fit", received),
                                    ("marked_fit", repaired),
                                ):
                                    result["targets"][delta][arm] = compare(
                                        fit_edit(paper, delta, body),
                                        goal,
                                        encoded,
                                        graph,
                                    )
                                    if args.skirt_context:
                                        result["targets"][delta][
                                            arm.replace("_fit", "_skirt")
                                        ] = compare(
                                            fit_edit(
                                                paper, delta, body, use_skirt=True
                                            ),
                                            goal,
                                            encoded,
                                            graph,
                                        )
                    except (ValueError, KeyError) as exc:
                        roster[(view, "target_incompatible")] += 1
                        cases.write(
                            json.dumps(dict(id=rid, target_incompatible=str(exc)))
                            + "\n"
                        )
                        continue
                    roster[(view, "graded")] += 1
                    roster[(view, source_kind)] += 1
                    roster[(view, "rejected")] += rejected
                    for delta, trial in result["targets"].items():
                        for arm, row in trial.items():
                            totals[(group, delta, arm)].append(row)
                    cases.write(json.dumps(result) + "\n")
    rows = []
    for (group, delta, arm), values in totals.items():
        rows.append(
            dict(
                group=group,
                delta_mm=delta,
                arm=arm,
                designs=len(values),
                mean_outline_mm=np.mean([v["mae"] for v in values]),
                worst_outline_mm=max(v["max_outline"] for v in values),
                worst_placement_mm=max(v["max_place"] for v in values),
                missing_seams=sum(v["missing_seams"] for v in values),
                exact=sum(v["exact"] for v in values),
            )
        )
    with (args.out / "aggregate.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out / "protocol.json").write_text(
        json.dumps(
            dict(
                script=sha(Path(__file__)),
                all_bottoms=args.all_bottoms,
                fit_profile=args.fit_profile,
                selection={str(k): v for k, v in roster.items()},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--skirt-context",
        action="store_true",
        help="Also recover saturated rise from adjacent upper skirt sides",
    )
    cli.add_argument(
        "--fit-profile",
        action="store_true",
        help="Also follow the supplied avatar's waist-to-hip profile",
    )
    cli.add_argument(
        "--all-bottoms",
        action="store_true",
        help="Include all straight-band bottoms with no top",
    )
    for name in ("root", "dataset", "out"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())

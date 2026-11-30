"""Edit cuff fullness on received cuts and score the resulting pieces against native redrafts."""

import argparse
import csv
import hashlib
import json
import random
from copy import deepcopy
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from assets.garment_programs.meta_garment import MetaGarment
from check_native_edit_alternatives import frozen_geometry
from compare_visible_repairs import pair
from receive_rectangle_repair import encode, receive
from test_frozen_seam_memory import parsed
from test_seams_after_coordinate_repair import manifests

from sewable.core.pattern import Pattern, load_garmentcode
from sewable.gen.schema import text_to_pattern
from sewable.harvest.reinstantiate import _plain


def redraft_spec(sid, body, design, change):
    parameters = deepcopy(design)
    ratio = parameters["sleeve"]["cuff"]["top_ruffle"]
    ratio["v"] *= change
    if not ratio["range"][0] <= ratio["v"] <= ratio["range"][1]:
        raise ValueError("Requested edit exceeds the native design limits")
    seed = int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16)
    np.random.seed(seed)
    random.seed(seed)
    return _plain(MetaGarment(sid, body, parameters).assembly().spec)


def redraft(sid, body, design, change):
    return load_garmentcode(redraft_spec(sid, body, design, change))


def joints(pattern, side):
    upper, lower = [], []
    for suffix in ("f", "b"):
        cuff = f"sl_{side}_cuff_{suffix}"
        for other, group in (
            (f"{side}_sleeve_{suffix}", upper),
            (f"sl_{side}_cuff_skirt_{suffix}", lower),
        ):
            if other not in pattern.panels:
                continue
            matches = [
                (a, b)
                for s in pattern.stitches
                for a, b in ((s.a, s.b), (s.b, s.a))
                if a[0] == other and b[0] == cuff
            ]
            if len(matches) != 1:
                raise ValueError("Expected one named joint per pair of cuff pieces")
            group.extend(matches)
    if len(upper) != 2 or len(lower) not in (0, 2):
        raise ValueError("Unsupported cuff assembly")
    return upper, lower


def circumference(pattern, refs, slot):
    return sum(pattern.edge(k[slot]).length() for k in refs)


def apply_width(pattern, upper, lower, width):
    result = pattern.copy()
    for seam, band in upper:
        panel = result.panels[band[0]]
        edge = result.edge(band)
        dx, dy = edge.end - edge.start
        if width / 2 <= abs(dy) or abs(dx) < 1e-6:
            raise ValueError("Requested width cannot be reached by lateral grading")
        scale = np.sqrt((width / 2) ** 2 - dy**2) / abs(dx)
        pieces = [panel] + [result.panels[a[0]] for a, b in lower if b[0] == band[0]]
        for piece in pieces:
            if any(e.kind != "line" for e in piece.edges):
                raise ValueError("Lateral grading is implemented for straight edges")
            piece.vertices[:, 0] *= scale
            piece.sync_edges()
    if abs(circumference(result, upper, 1) - width) > 1e-6:
        raise ValueError("The two cut halves did not attain the target circumference")
    return result


def outline(actual, goal, names):
    errors = []
    for n in sorted(names):
        x, y = [p.panels[n].vertices for p in (actual, goal)]
        errors.extend(np.linalg.norm((x - x.mean(0)) - (y - y.mean(0)), axis=1))
    return max(errors)


def model_ratio(model, upper):
    ratios = []
    for sleeve, band in upper:
        ops = model.get(pair(sleeve, band), [])
        if len(ops) != 1:
            raise ValueError("Unidentified cuff relation")
        op = ops[0]
        if op[0] == "seam_equal":
            ratios.append(1.0)
        elif op[0] == "gather":
            ratios.append(op[3] if tuple(op[1]) == sleeve else 1 / op[3])
        else:
            raise ValueError("Ease has no unique fullness ratio")
    return float(np.mean(ratios))


def received_cuts(cr, dr, pred, rid, workspace, editors=("single", "four", "fit")):
    geom = json.loads(dr["geometry_text"])
    raw = text_to_pattern("{}", geometry_text=dr["geometry_text"])[0]
    cuts = {"raw": raw}
    packet = encode(json.loads(cr["geometry_text"]), rid)
    with TemporaryDirectory(dir=workspace) as work:
        for editor in editors:
            repaired, _ = receive(geom, rid, packet, pred["text"], editor)
            fp = Path(work) / (editor + ".json")
            repaired.save(fp)
            cuts[editor] = Pattern.from_json(json.loads(fp.read_text()))
    return raw, cuts


def ratio_estimates(cut, upper, model, nominal):
    return {
        "geometry": circumference(cut, upper, 0) / circumference(cut, upper, 1),
        "model": model_ratio(model, upper),
        "equal": 1.0,
        "declared": nominal,
    }


def evaluate_case(a, rank, rid, cr, dr, pred):
    rows = []
    batch, shape, sid = rid.split(":")[0].split("__")
    folder = a.dataset / batch / shape / sid
    design = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
        "design"
    ]
    if design["left"]["enable_asym"]["v"]:
        raise ValueError("Expected symmetric design parameters")
    body = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
    nominal = design["sleeve"]["cuff"]["top_ruffle"]["v"]
    wrist = 10 * body["wrist"]
    raw, cuts = received_cuts(cr, dr, pred, rid, a.out.parent)
    release = frozen_geometry(
        load_garmentcode(
            json.loads((folder / (sid + "_specification.json")).read_text())
        ),
        raw,
    )
    targets = {
        c: frozen_geometry(redraft(sid, body, design, c), raw) for c in (0.9, 1.0, 1.1)
    }
    for side in ("left", "right"):
        upper, lower = joints(raw, side)
        names = {b[0] for _, b in upper} | {s[0] for s, _ in lower}
        reference_error = outline(targets[1.0], release, names)
        for c in (0.9, 1.1):
            goal = targets[c]
            desired = circumference(goal, upper, 1)
            opening = circumference(goal, upper, 0)
            if abs(desired - max(wrist, opening / (nominal * c))) > 0.01:
                raise ValueError("Native target disagrees with measured wrist/opening")
            for editor, cut in cuts.items():
                length = circumference(cut, upper, 0)
                ratios = ratio_estimates(cut, upper, parsed(pred), nominal)
                for rule, ratio in ratios.items():
                    w = max(wrist, length / (ratio * c))
                    output = apply_width(cut, upper, lower, w)
                    lower_error = ""
                    if lower:

                        def fullness(p, refs):
                            return circumference(p, refs, 0) / circumference(p, refs, 1)

                        lower_error = abs(
                            fullness(output, lower) - fullness(goal, lower)
                        )
                    rows.append(
                        {
                            "position": rank,
                            "side": side,
                            "change": c,
                            "repair": editor,
                            "rule": rule,
                            "native_at_wrist": int(abs(desired - wrist) < 0.01),
                            "baseline_redraft_max_mm": reference_error,
                            "width_error_mm": abs(
                                circumference(output, upper, 1) - desired
                            ),
                            "untreated_width_error_mm": abs(
                                circumference(cut, upper, 1) - desired
                            ),
                            "cuff_outline_max_mm": outline(output, goal, names),
                            "lower_ratio_error": lower_error,
                        }
                    )
    return rows


def cuff_roster(cohort, directory):
    if cohort == "broad":
        manifest = json.loads((directory / "protocol.json").read_text())
        ranks = {rank: rid for rank, rid, _ in manifest["cases"] if rank in (7, 10)}
        if set(ranks) != {7, 10}:
            raise ValueError("Missing previously selected cuff assemblies")
    elif cohort == "replication":
        ranks = dict.fromkeys([25, 31, 33, 43, 58, 63, 65, 79, 88, 90, 104, 109])
    else:
        ranks = dict.fromkeys([1, 3, 12, 16, 21, 32, 41, 93, 100, 101, 112, 122, 126])
    return ranks


def run(a):
    ranks = cuff_roster(a.cohort, a.assembly)
    ids, preds, paths = manifests(a.root, a.assembly, a.cohort)
    rows, failed = [], []
    with paths[0].open() as fc, paths[1].open() as fd:
        for rank, (cr, dr) in enumerate(
            islice(zip(map(json.loads, fc), map(json.loads, fd)), max(ranks)), 1
        ):
            if rank not in ranks:
                continue
            rid = ids[rank - 1]
            if not cr["id"] == dr["id"] == rid or ranks[rank] not in (None, rid):
                raise ValueError("Mismatched frozen input")
            try:
                result = evaluate_case(a, rank, rid, cr, dr, preds[rank - 1])
            except ValueError as exc:
                if a.cohort == "broad":
                    raise
                failed.append((rank, str(exc)))
            else:
                if len(result) != 64:
                    raise ValueError("Incomplete paired cuff experiment")
                rows.extend(result)
    if len(rows) // 64 + len(failed) != len(ranks):
        raise ValueError("Incomplete registered roster")
    if a.cohort != "broad":
        with a.out.with_suffix(".failures.csv").open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["position", "reason"])
            writer.writerows(failed)
    if rows:
        with a.out.open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "assembly", "dataset", "out"):
        cli.add_argument(field, type=Path)
    cli.add_argument(
        "--cohort",
        choices=("broad", "replication", "fresh", "fresh-broad"),
        default="broad",
    )
    run(cli.parse_args())

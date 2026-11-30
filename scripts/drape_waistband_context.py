"""Repeat the counterfactual height edit on a dressed avatar against a separate native redraft."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from compare_drape_surfaces import directed, read_surface
from prepare_recovered_drapes import record_json
from run_paired_drape import compute
from score_released_routed_seams import curve_distance
from test_frozen_seam_memory import sha
from test_waistband_height_edits import BANDS, draft, fit_edit
from test_waistband_saturation_twins import faults
from trace_draped_seams import extract_curves


def run(a):
    roster = [json.loads(l) for l in (a.twins / "cases.jsonl").read_text().splitlines()]
    case = next(r for r in roster if r["avatar"] == "default_body")
    batch, avatar, sid = case["id"].split(":")[0].split("__")
    folder = a.dataset / batch / avatar / sid
    body_file = folder / (sid + "_body_measurements.yaml")
    if avatar != "default_body" or sha(body_file) != case["body_sha256"]:
        raise ValueError("Wrong avatar")
    a.config = folder.parent / ("dataset_properties_" + avatar + ".yaml")
    a.idle_card = True
    body = BodyParameters(str(body_file))
    d = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())["design"]
    d["meta"]["wb"]["v"] = "StraightWB"
    d["meta"]["upper"]["v"] = None
    d["waistband"]["width"]["v"] = 0.4
    d["pencil-skirt"]["rise"]["v"] = 0.6 + 2 / (10 * body["hips_line"])
    cut = draft(d, body, sid, 0)
    damaged = dict(faults(cut))["four_sides"]
    papers = dict(
        target=draft(d, body, sid, -10),
        clean_edit=fit_edit(cut, -10, body, depth_evidence="consensus"),
        band=fit_edit(damaged, -10, body),
        consensus=fit_edit(damaged, -10, body, depth_evidence="consensus"),
    )
    a.out.mkdir(parents=True, exist_ok=True)
    paths = {}
    for label, spec in papers.items():
        p = a.out / "specs" / label / (sid + "_specification.json")
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and json.loads(p.read_text()) != spec:
            raise ValueError("Existing native solver input changed")
        if not p.exists():
            p.write_text(json.dumps(spec))
        paths[label] = p
    record_json(
        a.out / "protocol.json",
        dict(
            id=case["id"],
            body=sha(body_file),
            twins=sha(a.twins / "protocol.json"),
            config=sha(a.config),
            script=sha(Path(__file__)),
            specs={k: sha(v) for k, v in paths.items()},
        ),
    )
    runs = {}
    keys = None
    for n in (0, 1):
        for label in ("target", "band", "consensus", "clean_edit"):
            dest = a.out / (label + str(n))
            result = compute(paths[label], None, dest, a)
            record_json(dest / "result.json", result)
            phys = result.get("drape", {})
            row = dict(
                arm=label,
                repeat=n,
                static=phys.get("static"),
                body=phys.get("body_collisions"),
                self_intersections=phys.get("self_collisions"),
                failure=result.get("failure", ""),
            )
            surface = curves = None
            if phys and not row["failure"]:
                path = Path(phys["final_mesh"])
                surface = read_surface(path, 10)
                lines = extract_curves(path.parent, sid)
                joins = {
                    tuple(sorted((e["panel"], e["edge"]) for e in st)): i
                    for i, st in enumerate(papers[label]["pattern"]["stitches"])
                    if len(st) == 2 and sum(e["panel"] in BANDS for e in st) == 1
                }
                if keys is None:
                    keys = set(joins)
                if set(joins) != keys:
                    raise ValueError("Waist join addresses changed")
                curves = {k: lines[i] for k, i in joins.items() if i in lines}
            runs[label, n] = (row, surface, curves)
            print(label, n, row, flush=True)
    traced = set.intersection(
        *(set(curves) for row, surface, curves in runs.values() if curves is not None)
    )
    rows = []
    for (label, n), (row, surf, curves) in runs.items():
        for ref_n in (0, 1):
            _, ref, target_curves = runs["target", ref_n]
            s = dict(
                row,
                target_repeat=ref_n,
                waist_joins=len(keys or ()),
                traced=len(traced),
                waist_curve_mm="",
                surface_mm="",
            )
            if surf is not None and ref is not None:
                s["waist_curve_mm"] = (
                    np.mean(
                        [curve_distance(curves[k], target_curves[k]) for k in traced]
                    )
                    if traced
                    else ""
                )
                s["surface_mm"] = np.mean(
                    [
                        directed(surf, ref, 4096, 323)["mean_mm"],
                        directed(ref, surf, 4096, 324)["mean_mm"],
                    ]
                )
            rows.append(s)
    with (a.out / "aggregate.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("twins", "dataset", "system_dir", "texture", "out"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())

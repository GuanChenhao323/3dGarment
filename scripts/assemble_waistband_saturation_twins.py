"""Measure the sewn 3D waistband joins of four registered, paired grade requests."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from assemble_routed_seam_memory import assemble, distances
from test_frozen_seam_memory import sha
from test_waistband_height_edits import BANDS, draft, fit_edit
from test_waistband_saturation_twins import faults


def named_mesh(spec, path, resolution):
    path.write_text(json.dumps(spec))
    mesh, lines = assemble(path, resolution)
    keys = {}
    for index, stitch in enumerate(spec["pattern"]["stitches"]):
        if len(stitch) != 2:
            continue
        a, b = stitch
        if (a["panel"] in BANDS) == (b["panel"] in BANDS):
            continue
        key = tuple(sorted((s["panel"], s["edge"]) for s in stitch))
        if key in keys:
            raise ValueError("Duplicate waist join")
        keys[key] = lines.get(index)
    return mesh, keys


def run(args):
    rows = [
        json.loads(l) for l in (args.study / "cases.jsonl").read_text().splitlines()
    ]
    chosen = [r for r in rows if r["avatar"] == "random_body"][:4]
    if len(chosen) != 4:
        raise ValueError("Missing preregistered designs")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "protocol.json").write_text(
        json.dumps(
            dict(
                ids=[r["id"] for r in chosen],
                roster=sha(args.study / "protocol.json"),
                script=sha(Path(__file__)),
                delta_mm=-10,
            ),
            indent=2,
        )
    )
    fields = [
        "position",
        "margin_mm",
        "fault",
        "arm",
        "joins",
        "traced",
        "waist_curve_mm",
        "surface_mm",
        "failure",
    ]
    with (args.out / "aggregate.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        for position, case in enumerate(chosen, 1):
            batch, shape, sid = case["id"].split(":")[0].split("__")
            root = args.dataset / batch
            body_file = root / "random_body" / sid / (sid + "_body_measurements.yaml")
            if sha(body_file) != case["body_sha256"]:
                raise ValueError("Body changed")
            body = BodyParameters(str(body_file))
            d = yaml.safe_load(
                (root / shape / sid / (sid + "_design_params.yaml")).read_text()
            )["design"]
            d["meta"]["upper"]["v"] = None
            d["meta"]["wb"]["v"] = "StraightWB"
            d["waistband"]["width"]["v"] = 0.4
            cfg = yaml.safe_load(
                (root / "random_body/dataset_properties_random_body.yaml").read_text()
            )
            resolution = cfg["sim"]["config"]["resolution_scale"]
            for margin in (2, 14):
                d["pencil-skirt"]["rise"]["v"] = 0.6 + margin / (10 * body["hips_line"])
                original = draft(d, body, sid, 0)
                goal = draft(d, body, sid, -10)
                with TemporaryDirectory(dir=args.out) as tmp:
                    path = Path(tmp) / (sid + "_specification.json")
                    ref, wanted = named_mesh(goal, path, resolution)
                    variants = [("control", "repeat", goal)]
                    for fault, received in faults(original):
                        if fault not in ("clean", "four_sides"):
                            continue
                        for arm in ("band", "three", "consensus"):
                            result = fit_edit(
                                received,
                                -10,
                                body,
                                use_skirt=arm == "three",
                                allow_one_outlier=True,
                                depth_evidence="consensus"
                                if arm == "consensus"
                                else None,
                            )
                            variants.append((fault, arm, result))
                    cache = {}
                    evaluated = []
                    for fault, arm, cut in variants:
                        key = json.dumps(cut, sort_keys=True)
                        if key not in cache:
                            try:
                                surface, curves = named_mesh(cut, path, resolution)
                                if set(curves) != set(wanted):
                                    raise ValueError("Changed stitch incidence")
                                cache[key] = (
                                    surface,
                                    {k: v for k, v in curves.items() if v is not None},
                                    "",
                                )
                            except (ValueError, RuntimeError, AssertionError) as exc:
                                cache[key] = (None, {}, str(exc))
                        evaluated.append((fault, arm, *cache[key]))
                    common = {k for k, v in wanted.items() if v is not None}
                    for _, _, _, lines, error in evaluated:
                        if not error:
                            common.intersection_update(lines)
                    for fault, arm, surface, lines, error in evaluated:
                        item = dict(
                            position=position,
                            margin_mm=margin,
                            fault=fault,
                            arm=arm,
                            joins=len(wanted),
                            traced=len(common) if not error else 0,
                            failure=error,
                        )
                        if not error:
                            s = distances((surface, lines), ref, wanted, common)
                            item.update(
                                waist_curve_mm=np.mean(list(s["curves"].values()))
                                if common
                                else "",
                                surface_mm=s["release_surface_mm"],
                            )
                        writer.writerow(item)
                    f.flush()
                print(position, margin, len(common), len(wanted), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "dataset", "out"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())

"""Evaluate an area likelihood on the original mixed exports with the same native action grader."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from compare_drape_surfaces import read_surface
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from infer_draped_sleeve_panels_from_receipt import template_labels
from localize_sleeve_damage import digest
from match_draped_export_components import transfer_parts, welded
from mixed_sleeve_area_likelihood import predict_side, residual_models
from prepare_recovered_drapes import record_json
from rank_sleeve_repairs_by_material_area import mesh_at
from summarize_sleeve_material_repair import read as table
from test_mixed_export_gather_edits import grid_for, measure
from test_mixed_missing_gathers import infer, prepare_actions
from test_published_single_gather_edits import atomic_table


def evaluate(a, n, item, models, threshold, controls, tmp):
    folder = a.data.joinpath(*item["gid"].split("__"))
    sid = folder.name
    surface = folder / (sid + "_sim.ply")
    v, f = read_surface(surface, 1)
    _, fw = welded(v, f)
    tri = v[f]
    areas = 50 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    scale = simulation_settings(folder.parent / "dataset_properties_default_body.yaml")[
        "resolution_scale"
    ]
    result = []
    observations = {}
    for arm, received in (("plain", (1.0, 1.0)), ("both_1.50", (1.5, 1.5))):
        actions = prepare_actions(a.data, item, received)
        mesh = mesh_at(actions.incoming, tmp, sid, scale)
        vs, fs, labels = template_labels(mesh)
        parts, _ = transfer_parts(mesh, vs, fs, labels, v, f, fw, controls=True)
        obs = measure(areas, parts["component_graph_mesh"])
        grid = grid_for(actions)
        accepted = np.all(obs > 0)
        baseline = infer(grid, obs, threshold) if accepted else None
        check = controls[n, arm]
        prev = (
            None
            if not int(check["returned"])
            else [float(check[k]) for k in ("left_q", "right_q")]
        )
        if (baseline is None) != (prev is None) or (
            prev is not None and not np.allclose(baseline, prev, rtol=0, atol=1e-8)
        ):
            raise ValueError(
                "Frozen acquisition or threshold readout did not reproduce"
            )
        observations[arm] = dict(
            areas=obs.tolist(),
            grid=[
                [[q, None if x is None else x.tolist()] for q, x in nodes]
                for nodes in grid
            ],
        )
        methods = {"frozen_threshold": (baseline, (None, None))}
        for name, fit in models.items():
            pair = []
            for i, nodes in enumerate(grid):
                side = slice(2 * i, 2 * i + 2)
                local = [(q, x[side] if x is not None else None) for q, x in nodes]
                pair.append(
                    predict_side(local, obs[side], fit) if accepted else (None, None)
                )
            qs, prob = zip(*pair)
            methods[name] = (None if any(q is None for q in qs) else qs, prob)
        for name, (qs, prob) in methods.items():
            rp, ep = actions.grade(qs)
            selected = "" if qs is None else "".join(str(int(q > 1)) for q in qs)
            if name == "frozen_threshold" and tuple(
                int(check[k]) for k in ("repair", "edit")
            ) != (rp["full"], ep["full"]):
                raise ValueError("Original native score not reproduced")
            result.append(
                dict(
                    rank=n,
                    arm=arm,
                    source_mask=item["mask"],
                    method=name,
                    selected=selected,
                    returned=int(qs is not None),
                    exact=int(selected == item["mask"]),
                    repair=rp["full"],
                    edit=ep["full"],
                    joint=rp["full"] * ep["full"],
                    repair_mm=rp["sleeve_mm"],
                    edit_mm=ep["sleeve_mm"],
                    left_q=qs[0] if qs else None,
                    right_q=qs[1] if qs else None,
                    left_active=prob[0],
                    right_active=prob[1],
                )
            )
    record_json(
        a.out / f"r{n:03}_measurements.json",
        dict(surface=digest(surface), arms=observations),
    )
    return result


def run(a):
    plan = a.cohort / "protocol.json"
    old = read(a.geometry / "protocol.json")
    if old["cohort"] != digest(plan):
        raise ValueError("Different mixed-intent cohort")
    models = residual_models(table(a.calibration))
    threshold = old["tolerance"]
    controls = {
        (int(r["rank"]), r["arm"]): r
        for r in table(a.geometry / "scores.csv")
        if r["method"] == "component_graph_mesh"
    }
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        dict(
            cohort=digest(plan),
            acquisition=digest(a.geometry / "scores.csv"),
            threshold=threshold,
            calibration=digest(a.calibration),
            script=digest(Path(__file__)),
            model=digest(Path(__file__).with_name("mixed_sleeve_area_likelihood.py")),
            prior_active=0.5,
            uniform_active_prior=True,
            shrinkage=0.5,
            quadrature=32,
        ),
    )
    result = []
    roster = read(plan)["roster"]
    for n, item in enumerate(roster[:1] if a.first else roster, 1):
        path = a.out / f"r{n:03}.csv"
        if not path.exists():
            with TemporaryDirectory(dir=a.out) as tmp:
                atomic_table(
                    path, evaluate(a, n, item, models, threshold, controls, Path(tmp))
                )
        result.extend(table(path))
    if not a.first:
        atomic_table(a.out / "scores.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "cohort", "geometry", "calibration", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--first", action="store_true")
    run(p.parse_args())

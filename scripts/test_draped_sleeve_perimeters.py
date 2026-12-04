"""Estimate gather amounts from the observed borders of registered draped sleeve panels."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from identify_equal_length_caps_from_surface import cut_area
from infer_missing_unilateral_amount_from_area import side_fit
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from rank_sleeve_repairs_by_material_area import NAMES, mesh_at, observe
from summarize_sleeve_material_repair import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table

from sewable.core.pattern import load_garmentcode


def border_length(vertices, faces):
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges, counts = np.unique(np.sort(edges, axis=1), return_counts=True, axis=0)
    if counts.max() > 2:
        raise ValueError("Nonmanifold sleeve panel")
    border = edges[counts == 1]
    if not len(border) or not np.all(np.unique(border, return_counts=True)[1] == 2):
        raise ValueError("Incomplete sleeve boundary")
    return np.linalg.norm(vertices[border[:, 0]] - vertices[border[:, 1]], axis=1).sum()


def features(doc):
    panels = load_garmentcode(doc).panels
    return np.array(
        [
            (
                np.sqrt(cut_area(panels[name])),
                sum(e.length() for e in panels[name].edges),
            )
            for name in NAMES
        ]
    )


def evaluate(data, item, rank, old, tmp):
    case = prepare_actions(data, item)
    folder = data.joinpath(*item["gid"].split("__"))
    sid = folder.name
    scale = simulation_settings(folder.parent / "dataset_properties_default_body.yaml")[
        "resolution_scale"
    ]
    renderer = mesh_at(case.source, tmp, sid, scale)
    hashes = {
        k: digest(folder / (sid + ext))
        for k, ext in (("pose", "_sim.ply"), ("box", "_boxmesh.ply"))
    }
    surface = observe(renderer, folder, hashes, panel_measure=border_length)
    drape = np.column_stack([np.sqrt(surface["drape"]), surface["panel_measure"]])
    archived = features(case.source)
    mask = old["selected"]
    grids = []
    for i, (_, hi) in enumerate(case.bounds):
        nodes = []
        if mask[i] == "1":
            for q in np.linspace(1.0, hi, 5):
                qs = (float(q), 1.0) if i == 0 else (1.0, float(q))
                doc = case.candidate(qs)
                nodes.append(
                    (
                        float(q),
                        features(doc)[2 * i : 2 * i + 2] if doc is not None else None,
                    )
                )
        grids.append(nodes)
    rows = []
    for name, obs, columns in (
        ("drape_area", drape, [0]),
        ("drape_perimeter", drape, [1]),
        ("drape_both", drape, [0, 1]),
        ("flat_perimeter", archived, [1]),
    ):
        values = []
        for i, nodes in enumerate(grids):
            if mask[i] == "0":
                values.append(1.0)
                continue
            path = [(q, None if v is None else v[:, columns].ravel()) for q, v in nodes]
            fit = side_fit(path, obs[2 * i : 2 * i + 2, columns].ravel())
            if fit is None:
                raise ValueError("No usable fit for previously active side")
            values.append(fit[1])
        qs = tuple(values)
        rp, ep = case.grade(qs)
        if name == "drape_area" and (
            max(
                abs(x - float(old[k]))
                for x, k in zip(qs, ("left_q", "right_q"), strict=True)
            )
            > 1e-7
            or (rp["full"], ep["full"]) != (int(old["repair"]), int(old["edit"]))
        ):
            raise ValueError("Changed continuous-area baseline")
        rows.append(
            dict(
                rank=rank,
                source=item["mask"],
                input_mask=mask,
                method=name,
                left_q=qs[0],
                right_q=qs[1],
                repair=rp["full"],
                edit=ep["full"],
                joint=rp["full"] * ep["full"],
                repair_mm=rp["sleeve_mm"],
                edit_mm=ep["sleeve_mm"],
            )
        )
    return rows


def run(a):
    roster = read(a.enrollment / "protocol.json")["roster"]
    replay = {int(r["rank"]): r for r in table(a.replay)}
    if len(roster) != 18 or set(replay) != set(range(1, 19)):
        raise ValueError("Incomplete roster")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        dict(
            enrollment=digest(a.enrollment / "protocol.json"),
            replay=digest(a.replay),
            script=digest(Path(__file__)),
            surface=digest(
                Path(__file__).with_name("rank_sleeve_repairs_by_material_area.py")
            ),
            actions=digest(Path(__file__).with_name("test_mixed_missing_gathers.py")),
        ),
    )
    rows = []
    for rank, item in enumerate(roster[:1] if a.first else roster, 1):
        dest = a.out / f"r{rank:03}.csv"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as temp:
                atomic_table(
                    dest, evaluate(a.data, item, rank, replay[rank], Path(temp))
                )
        rows.extend(table(dest))
    if not a.first:
        atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "enrollment", "replay", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--first", action="store_true")
    run(p.parse_args())

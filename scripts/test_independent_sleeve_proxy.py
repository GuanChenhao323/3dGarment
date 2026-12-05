"""Prospective digital trial of independently reconstructed proxy drapes on bilateral sleeves."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from compare_drape_surfaces import read_surface
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from exchange_sleeve_refinements import author_record, request
from infer_draped_sleeve_panels_from_receipt import template_labels
from localize_sleeve_damage import digest
from match_draped_export_components import transfer_parts, welded
from prepare_recovered_drapes import record_json
from rank_sleeve_repairs_by_material_area import mesh_at
from summarize_mixed_export_edits import read as table
from test_mixed_export_gather_edits import grid_for, measure
from test_mixed_missing_gathers import infer, prepare_actions
from test_published_single_gather_edits import atomic_table
from test_sender_drape_refinements import decode, encode

from sewable.core.sleeve_record import unpack_sleeves

ARMS = {
    "plain": (1.0, 1.0),
    "both": (1.5, 1.5),
    "left": (1.5, 1.0),
    "right": (1.0, 1.5),
}


def assess(a, rank, item, tolerance, tmp):
    folder = a.data.joinpath(*item["gid"].split("__"))
    sid = folder.name
    posed, faces = read_surface(folder / (sid + "_sim.ply"), 1)
    _, welded_faces = welded(posed, faces)
    tri = posed[faces]
    area = 50 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    scale = simulation_settings(folder.parent / "dataset_properties_default_body.yaml")[
        "resolution_scale"
    ]
    bounds, first, full = author_record(a.data, item)

    def hint(spec, grid):
        pair = None
        if spec is not None:
            mesh = mesh_at(spec, tmp, sid, scale)
            vs, fs, labels = template_labels(mesh)
            parts, _ = transfer_parts(mesh, vs, fs, labels, posed, faces, welded_faces)
            obs = measure(area, parts["component_graph_mesh"])
            if np.all(obs > 0):
                pair = infer(grid, obs, tolerance)
        return {
            "returned": int(pair is not None),
            "selected": "".join(str(int(q > 1)) for q in pair)
            if pair is not None
            else "",
            "left_q": pair[0] if pair is not None else None,
            "right_q": pair[1] if pair is not None else None,
        }

    plain = ARMS["plain"]
    sender = prepare_actions(a.data, item, plain)
    canonical = hint(sender.incoming, grid_for(sender))
    flagged = encode([full], [canonical], False)
    implicit = encode([full], [canonical], True)
    truth = unpack_sleeves(full, bounds)
    rows = []
    for arm, incoming in ARMS.items():
        # Independently rebuild the receiver template from its actual receipt.
        receiver = prepare_actions(a.data, item, incoming)
        grid = grid_for(receiver)
        raw = hint(receiver.incoming, grid)
        normalized = raw if incoming == plain else hint(receiver.candidate(plain), grid)
        for name, data, side, shared in (
            ("full", full, None, False),
            ("sender_bitmap", flagged, raw, False),
            ("shared_canonical", implicit, normalized, True),
        ):
            send_flag = request(first, [canonical])
            recv_flag = request(first, [side]) if side is not None else None
            readable = True
            if side is None:
                pair = truth
            elif shared and send_flag != recv_flag:
                # A single bilateral record has exactly one optional suffix byte.
                try:
                    decode(data, [bounds], [side], True)
                except ValueError:
                    pair = None
                    readable = False
                else:
                    raise ValueError("Decoder accepted an inconsistent suffix length")
            else:
                decoded, _ = decode(data, [bounds], [side], shared)
                pair = decoded[0]
            repair, edit = receiver.grade(pair)
            rows.append(
                {
                    "rank": rank,
                    "arm": arm,
                    "method": name,
                    "bytes": len(data),
                    "sender_requested": int(bool(send_flag[0])),
                    "receiver_would_request": int(bool(recv_flag[0]))
                    if recv_flag is not None
                    else None,
                    "readable": int(readable),
                    "same_as_full": int(pair == truth),
                    "repair": repair["full"],
                    "edit": edit["full"],
                    "joint": int(repair["full"] and edit["full"]),
                    "repair_mm": repair["sleeve_mm"],
                    "edit_mm": edit["sleeve_mm"],
                    "cap_mm": edit["cap_mm"],
                }
            )
    return rows


def run(a):
    cohort = read(a.cohort / "protocol.json")
    previous = a.previous / "geometry/protocol.json"
    if (
        cohort["positions"] != [1345, 1728]
        or cohort["fourth_window"] != digest(a.previous / "protocol.json")
        or read(previous)["cohort"] != cohort["fourth_window"]
    ):
        raise ValueError("Unexpected future design window or calibration")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(a.cohort / "protocol.json"),
            "calibration": digest(previous),
            "selection": "all bilateral designs in enrollment order; no outcome filtering",
            "arms": {k: list(v) for k, v in ARMS.items()},
            "per_message": 1,
            "code": digest(Path(__file__)),
            "source_codec": digest(
                Path(__file__).with_name("test_sender_drape_refinements.py")
            ),
        },
    )
    rows = []
    for n, item in enumerate(cohort["roster"], 1):
        if item["mask"] != "11":
            continue
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            with TemporaryDirectory(dir=a.out) as tmp:
                atomic_table(
                    dest, assess(a, n, item, read(previous)["tolerance"], Path(tmp))
                )
        rows.extend(table(dest))
    if not rows:
        raise ValueError("Empty bilateral subset")
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "previous", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())

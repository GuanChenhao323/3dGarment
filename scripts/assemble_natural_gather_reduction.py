"""Trace naturally occurring reduction-decision errors onto the two sleeve caps."""

import argparse
from pathlib import Path

import numpy as np
from assemble_external_arc_edit import all_caps, cap_roles
from assemble_missed_mixed_gather import inspect_cut, prepare_settings, store
from audit_published_hem_body_contacts import native_avatar
from calibrate_full_sleeve_edges import ordered_curves
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from measure_aligned_sleeve_caps import compare
from prepare_recovered_drapes import record_json
from score_released_routed_seams import curve_distance
from screen_published_gather_reductions import decisions, move
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric


def cap_scores(reference, candidate, method, stage):
    if set(reference) != set(candidate):
        raise ValueError("Changed cap panels")
    for side in ("left", "right"):
        names = sorted(n for n in reference if n.startswith(side + "_"))
        if len(names) != 2 or any(
            reference[n].keys() != candidate[n].keys() for n in names
        ):
            raise ValueError("Different cap-edge correspondence")
        a, b = [], []
        for n in names:
            for edge in sorted(reference[n]):
                a.append(candidate[n][edge])
                b.append(reference[n][edge])
        raw, centered, shape = compare(a, b, 101)
        yield {
            "method": method,
            "stage": stage,
            "side": side,
            "edges": len(a),
            "stations": 101,
            "mean_edge_distance_mm": float(
                np.mean([curve_distance(x, y) for x, y in zip(a, b, strict=True)])
            ),
            "rms_mm": raw,
            "centered_rms_mm": centered,
            "shape_rms_mm": shape,
        }


def prepare(a, item, event, rows):
    folder = a.data.joinpath(*item["gid"].split("__"))
    prepare_settings(a, folder)
    actions = prepare_actions(a.data, item, (1.0, 1.0))
    traces, flags = decisions(
        item["mask"], actions.declared, actions.bounds, float(event["decrement"])
    )
    truth = traces["exact"]
    target = move(actions, actions.source, truth[0], truth[-1])
    records = {
        r["method"]: r
        for r in rows
        if r["rank"] == event["rank"] and r["decrement"] == event["decrement"]
    }
    wrong = next(
        m for m in ("center", "endpoint", "split") if flags[m] != flags["exact"]
    )
    routes = []
    tracks = {}
    for method in ("target", wrong, "queried"):
        doc = target
        if method != "target":
            qs = traces[method]
            doc = actions.candidate(qs[0])
            for j in (1, 2):
                doc = move(actions, doc, qs[j - 1], qs[j])
            g = metric(doc, target)
            prior = records[method]
            if (
                int(g["full"]) != int(prior["increase_pass"])
                or abs(g["sleeve_mm"] - float(prior["increase_mm"])) > 1e-6
            ):
                raise ValueError("Different CAD result from registered natural replay")
        spec = store(a.out, folder.name, doc)
        routes.append({"method": method, "cut": spec.parent.name})
        roles = cap_roles(doc)
        knots = ordered_curves(
            spec, a.resolution, {k: k for group in roles.values() for k in group}
        )
        tracks[method] = {p: {k: knots[k] for k in keys} for p, keys in roles.items()}
    atomic_table(a.out / "routes.csv", routes)
    atomic_table(
        a.out / "welded.csv",
        [
            r
            for m in (wrong, "queried")
            for r in cap_scores(tracks["target"], tracks[m], m, "welded")
        ],
    )
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(a.cohort / "protocol.json"),
            "replay": digest(a.trace / "replay.csv"),
            "case": int(event["rank"]),
            "decrement": float(event["decrement"]),
            "wrong": wrong,
            "routes": digest(a.out / "routes.csv"),
            "config": digest(a.config),
            "mesh_resolution": a.resolution,
        },
    )


def settle(a, item):
    f = read(a.out / "protocol.json")
    folder = a.data.joinpath(*item["gid"].split("__"))
    sim = prepare_settings(a, folder)
    if (f["code"], f["cohort"], f["replay"], f["config"], f["routes"]) != (
        digest(Path(__file__)),
        digest(a.cohort / "protocol.json"),
        digest(a.trace / "replay.csv"),
        digest(a.config),
        digest(a.out / "routes.csv"),
    ):
        raise ValueError("Changed registered source or simulation")
    body = native_avatar(a.body)
    accepted = {}
    quality, grades = [], []
    for route in table(a.out / "routes.csv"):
        m = route["method"]
        spec = a.out / "cuts" / route["cut"] / (folder.name + "_specification.json")
        tracks, row = inspect_cut(spec, a, sim, body, reader=all_caps)
        quality.append({"method": m, **row})
        atomic_table(a.out / "quality.csv", quality)
        if row["valid"] and tracks is not None:
            accepted[m] = tracks
        if m != "target" and m in accepted and "target" in accepted:
            grades.extend(cap_scores(accepted["target"], accepted[m], m, "settled"))
            atomic_table(a.out / "settled.csv", grades)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("prepare", "settle"))
    for name in (
        "data",
        "cohort",
        "trace",
        "reference",
        "system",
        "body",
        "texture",
        "out",
    ):
        p.add_argument(name, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    plan = a.cohort / "protocol.json"
    if read(a.trace / "protocol.json")["roster"] != digest(plan):
        raise ValueError("Wrong natural cohort")
    events = [r for r in table(a.trace / "screen.csv") if r["selection"] == "event"]
    (event,) = events
    item = read(plan)["roster"][int(event["rank"]) - 1]
    if a.phase == "prepare":
        prepare(a, item, event, table(a.trace / "replay.csv"))
    else:
        settle(a, item)

"""Identify first contact in a recorded crossing update of a source garment."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from check_assembly_reset import FORCE
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from discordant_assembly import prepare
from paired8_transfer import load_sources, reference
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.assembly import direct_response as direct
from experiments.assembly import swept_pair as sweep
from experiments.assembly import trace_substeps as trace
from sewable.pipeline import xpbd, xpbd_warp
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata

SPEC = Path("docs/crossing-update.md")
ARMS = trace.ARMS
TRACE = "34c2d4a4a97954c9706e809a6140d6e8e249e4c1af216660bce3eee315455a41"


DIRECT = "297f4f4b3d9eea38081f9d9c9a55d65cfac6e2e3e6a6584b63e40bd66529e61a"


def intersects(x):
    return bool(
        trace.remote(x, np.arange(6, dtype=np.int32).reshape(2, 3), np.arange(6))
    )


def classify(stages, hits, x, faces, earlier):
    entry = {tuple(r["pair"]): r for r in earlier}
    if set(entry) != hits[-3] or len(entry) != len(earlier):
        raise ValueError("Entry set changed")
    records = []
    for pair in sorted(hits[-1] | hits[-3]):
        terminal = pair in hits[-1]
        end = len(hits) - 1 if terminal else len(hits) - 3
        k = 1 + max(i for i in range(end) if pair not in hits[i])
        idx = faces[list(pair)].ravel()
        if len(set(idx)) != 6:
            raise ValueError("Adjacent triangles")
        earlier_pair = entry.get(pair)
        response = "not_entry"
        if earlier_pair:
            outcome = (
                ("reappeared" if stages[k] in trace.CONTACT else "survived")
                if terminal
                else "resolved"
            )
            if earlier_pair["outcome"] != outcome:
                raise ValueError("Different outcome")
            response = (
                "none"
                if not earlier_pair["direct"]
                else "sufficient"
                if earlier_pair["separated"]
                else "insufficient"
            )
        records.append(
            {
                "pair": list(pair),
                "terminal": int(terminal),
                "onset": stages[k],
                "response": response,
                **sweep.classify(x[k - 1][idx], x[k][idx], intersects),
            }
        )
    return records


def probe(mesh, body, cfg, history, prior, expected, earlier):
    wp = xpbd_warp.wp
    launch = wp.launch
    active = 10 * expected["frame"] + expected["substep"]
    states = []
    index = -1

    def intercept(kernel, *args, **kwargs):
        nonlocal index
        result = launch(kernel, *args, **kwargs)
        if kernel is xpbd_warp.k_integrate:
            index += 1
        if index == active and kernel in (
            xpbd_warp.k_integrate,
            xpbd_warp.k_body_collision,
            xpbd_warp.k_apply_deltas,
        ):
            params = args[1]
            if kernel is xpbd_warp.k_integrate:
                states.append(params[-1].numpy().astype(float) * 1000)
            states.append(params[0].numpy().astype(float) * 1000)
        return result

    with patch.object(wp, "launch", intercept):
        event = trace.observe(mesh, body, cfg, history, prior)
    if (
        event != expected
        or wp.launch is not launch
        or len(states) != len(expected["stages"])
    ):
        raise ValueError("Trajectory drift")
    nodes = xpbd.build_constraints(mesh, cfg).node
    hits = [trace.remote(s, mesh.faces, nodes) for s in states]
    if [sorted(map(tuple, h)) for h in event["hits"]] != [sorted(h) for h in hits]:
        raise ValueError("Stage mismatch")
    return classify(event["stages"], hits, states, mesh.faces, earlier)


def vote(pairs):
    kinds = {p["type"] for p in pairs if p["terminal"] and p["onset"] == "integrate"}
    if not kinds:
        return "other"
    if "uncertain" in kinds:
        return "uncertain"
    return next(iter(kinds)) if len(kinds) == 1 else "mixed"


def tables(rows):
    votes = []
    types = []
    if len(rows) != 6:
        raise ValueError("Incomplete study")
    for arm in ARMS:
        ballots = Counter(vote(r[arm]) for r in rows)
        if ballots["other"] != 1:
            raise ValueError("Wrong decision group")
        votes.append(
            {
                "arm": arm,
                "n": 6,
                **{k: ballots[k] for k in ("ee", "vf", "uncertain", "mixed", "other")},
            }
        )
        groups = Counter(
            (p["terminal"], p["onset"], p["response"], p["type"])
            for r in rows
            for p in r[arm]
        )
        for (end, stage, kind, category), count in sorted(groups.items()):
            types.append(
                {
                    "arm": arm,
                    "terminal": end,
                    "update": stage,
                    "response": kind,
                    "contact": category,
                    "n": count,
                }
            )
        if sum(groups.values()) != (21 if arm == "both" else 17):
            raise ValueError("Wrong pair count")
    return {"swept_pair_votes.csv": votes, "swept_pair_types.csv": types}


def run(val, adr, refs, root, first, published):
    meta, cfg, _ = prepare(val, adr, refs, root)
    src = root / "assembly_forces"
    m, idx = inputs(src, "all", "check_assembly_forces")
    if (
        m["study"] != meta
        or digest(src / "all/done.json") != FORCE
        or any(digest(src / k) != v for k, v in idx.items())
        or cfg.backend != "warp"
        or cfg.device != "cpu"
        or cfg.substeps != 10
        or cfg.iterations != 1
        or cfg.closed_seams
        or cfg.self_collision_every != 1
        or not cfg.self_collision
        or cfg.jitter_mm
        or cfg.stop_at_static
        or any(xpbd.gravity_scale_at(f, cfg) for f in range(40))
    ):
        raise ValueError("Changed simulation")
    parent = read(src / "results.json")
    selected = [(j, r) for j, r in enumerate(parent) if r["clear"]]
    if len(parent) != 7 or len(selected) != 6:
        raise ValueError("Changed placement support")
    folder = root / "trace_substeps"
    index = read(folder / "all/done.json")
    oldstamp = read(folder / "protocol.json")
    if (
        digest(folder / "all/done.json") != TRACE
        or digest(folder / "protocol.json") != index["source"]
        or any(digest(folder / k) != v for k, v in index["files"].items())
        or oldstamp["code"] != digest(Path(trace.__file__))
        or oldstamp["spec"] != digest(trace.SPEC)
        or oldstamp["solver"] != digest(Path(xpbd_warp.__file__))
        or oldstamp["input"] != FORCE
    ):
        raise ValueError("Trace inputs changed")
    original = read(folder / "results.json")
    if [t["rank"] for t in original] != [r["rank"] for j, r in selected]:
        raise ValueError("Trace order changed")
    source = root / "direct_vt"
    manifest = read(source / "all/done.json")
    proof = read(source / "protocol.json")
    if (
        digest(source / "all/done.json") != DIRECT
        or digest(source / "protocol.json") != manifest["source"]
        or proof["code"] != digest(Path(direct.__file__))
        or proof["trace"] != TRACE
        or any(digest(source / k) != v for k, v in manifest["files"].items())
    ):
        raise ValueError("Direct response archive drift")
    responses = read(source / "results.json")
    if [r["rank"] for r in responses] != [r["rank"] for r in original]:
        raise ValueError("Direct contact order")
    out = root / "swept_pairs"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "geometry": digest(Path(sweep.__file__)),
        "direct": DIRECT,
        "input": FORCE,
        "trace": TRACE,
        "spec": digest(SPEC),
        "solver": digest(Path(xpbd_warp.__file__)),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "check_assembly_forces",
                    "check_assembly_reset",
                    "audit_assembly_crossings",
                    "diagnose_assembly_stages",
                )
            ),
        },
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        old = read(out / ("all" if published else "first") / "done.json")
        if (
            stamp != read(out / "protocol.json")
            or old["source"] != digest(out / "protocol.json")
            or any(digest(out / k) != v for k, v in old["files"].items())
        ):
            raise ValueError("Trace replay changed")
    truth = load_sources(val, adr, refs)[-1]
    body = procedural_body()
    rows = []
    for j, r in selected[:1] if first else selected:
        i = r["rank"]
        obj = reference(truth[i - 1])[0]
        mesh = mesh_pattern(obj, 25, use_triangle=True)
        mesh.x = place_metadata(mesh, obj)
        row = {"rank": i}
        for arm in ARMS:
            with np.load(src / f"{j:02d}_{arm}.npz", allow_pickle=False) as z:
                row[arm] = probe(
                    mesh,
                    body if arm == "both" else None,
                    cfg,
                    z["history"],
                    r[arm],
                    original[len(rows)][arm],
                    responses[len(rows)][arm],
                )
        rows.append(row)
        print("reproduced", len(rows), flush=True)
    if not first and rows[:1] != read(out / "pilot.json"):
        raise ValueError("Pilot changed")
    files = {} if first else tables(rows)
    part = "first" if first else "all"
    key = "pilot.json" if first else "results.json"
    if published:
        if read(out / key) != rows:
            raise ValueError("Trace changed")
    else:
        record_json(out / key, rows)
        finish(out, part, {key: digest(out / key)}, files)
    for k, t in files.items():
        p = out / part / k
        if p.read_bytes() != render(t) or (
            published and Path("reports", k).read_bytes() != render(t)
        ):
            raise ValueError("Table changed")
        print(k, digest(p))
    print(digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for flag in ("first", "published"):
        g.add_argument("--" + flag, action="store_true")
    run(**vars(p.parse_args()))

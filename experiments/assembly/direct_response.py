"""Replay isolated face contacts on the original Warp grid without modifying simulation."""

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

from experiments.assembly import trace_substeps as trace
from sewable.pipeline import xpbd, xpbd_warp
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata

SPEC = Path("docs/assembly-pair-contact.md")
ARMS = trace.ARMS
TRACE = "34c2d4a4a97954c9706e809a6140d6e8e249e4c1af216660bce3eee315455a41"


def mask(nodes, a, b):
    if set(nodes[a]) & set(nodes[b]):
        raise ValueError("Virtual adjacency")
    keep = np.concatenate([a, b])
    m = np.full_like(nodes, nodes[a[0]])
    m[keep] = nodes[keep]
    return m


def isolate(launch, params, faces, pair):
    wp = xpbd_warp.wp
    x, xs, w, _, _, _, node, grid, radius, thickness, _, full, _ = params
    n = len(node)
    a, b = faces[list(pair)]
    ids = np.concatenate([a, b])
    if len(np.unique(ids)) != 6 or not x.device.is_cpu:
        raise ValueError("Not disjoint CPU faces")
    delta = wp.zeros(n, dtype=wp.vec3, device="cpu")
    count = wp.zeros(n, dtype=float, device="cpu")
    contacts = wp.zeros(1, dtype=int, device="cpu")

    def integers(x):
        return wp.array(np.asarray(x, dtype=np.int32), dtype=int, device="cpu")

    for q, t in ((a, b), (b, a)):
        args = [
            x,
            xs,
            w,
            *[integers([j]) for j in q],
            integers(mask(node.numpy(), q, t)),
            grid,
            radius,
            thickness,
            delta,
            count,
            contacts,
        ]
        launch(xpbd_warp.k_self_vertex_triangle, 1, args, device="cpu")
    k = int(contacts.numpy()[0])
    c = count.numpy().copy()
    if not (
        0 <= k <= 6 and c.sum() == c[ids].sum() == 4 * k and (c <= full.numpy()).all()
    ):
        raise ValueError("Inconsistent isolated contact counts")
    copy = wp.clone(x)
    launch(xpbd_warp.k_apply_deltas, n, [copy, delta, count, 1.0], device="cpu")

    def crosses(y):
        return bool(
            trace.remote(
                y.numpy()[ids].astype(float) * 1000,
                np.arange(6, dtype=np.int32).reshape(2, 3),
                np.arange(6),
            )
        )

    if not crosses(x) or (not k and not crosses(copy)):
        raise ValueError("Pair was not an entry hit")
    return {
        "pair": list(pair),
        "direct": k,
        "all_updates": int(full.numpy()[ids].sum()),
        "separated": int(not crosses(copy)),
    }


def probe(mesh, body, cfg, history, prior, expected):
    wp = xpbd_warp.wp
    launch = wp.launch
    index = -1
    rows = []
    seen = False
    active = 10 * expected["frame"] + expected["substep"]
    endings = {(i, j): s for i, j, s in expected["onset"]}

    def intercept(kernel, *args, **kwargs):
        nonlocal index, seen
        result = launch(kernel, *args, **kwargs)
        if kernel is xpbd_warp.k_integrate:
            index += 1
        if kernel is xpbd_warp.k_self_vertex_triangle and index == active:
            if seen:
                raise ValueError("Repeated query")
            seen = True
            p = args[1]
            for pair in expected["hits"][-3]:
                r = isolate(launch, p, mesh.faces, pair)
                s = endings.get(tuple(pair))
                if s is None:
                    r["outcome"] = "resolved"
                elif s in trace.CONTACT:
                    r["outcome"] = "reappeared"
                else:
                    if s != "integrate":
                        raise ValueError("Non-integration survivor")
                    r["outcome"] = "survived"
                rows.append(r)
        return result

    with patch.object(wp, "launch", intercept):
        event = trace.observe(mesh, body, cfg, history, prior)
    if not seen or event != expected or wp.launch is not launch:
        raise ValueError("Reference trace changed")
    return rows


def vote(pairs):
    results = [p["direct"] > 0 for p in pairs if p["outcome"] == "survived"]
    if not results:
        return "other"
    if not any(results):
        return "absent"
    return "active" if all(results) else "mixed"


def tables(rows):
    counts = []
    groups = []
    for arm in ARMS:
        q = Counter(vote(r[arm]) for r in rows)
        if len(rows) != 6 or q["other"] != 1:
            raise ValueError("Cohort changed")
        counts.append(
            {
                "arm": arm,
                "n": 6,
                "integration": 5,
                **{k: q[k] for k in ("absent", "active", "mixed", "other")},
                "inspect_geometry": int(q["absent"] >= 3),
                "compare_response": int(q["active"] >= 3),
            }
        )
        for tag in ("survived", "resolved", "reappeared"):
            x = [p for r in rows for p in r[arm] if p["outcome"] == tag]
            groups.append(
                {
                    "arm": arm,
                    "outcome": tag,
                    "pairs": len(x),
                    "direct": sum(p["direct"] > 0 for p in x),
                    "contacts": sum(p["direct"] for p in x),
                    "no_updates": sum(not p["all_updates"] for p in x),
                    "isolated_clear": sum(p["separated"] for p in x),
                }
            )
    return {"directvt_counts.csv": counts, "directvt_pairs.csv": groups}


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
    out = root / "direct_vt"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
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

"""Observe which unmodified CPU position update precedes persistent crossings in one substep."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from audit_assembly_crossings import detect
from check_assembly_reset import FORCE
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from diagnose_assembly_stages import nonlocal_hits
from direct_gather_mode import finish
from discordant_assembly import prepare
from paired8_transfer import load_sources, reference
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.pipeline import xpbd, xpbd_warp
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata

SPEC = Path("docs/assembly-substeps.md")
ARMS = ("both", "sew")
CONTACT = ("vt", "vv")
STAGES = ("integrate", "stretch", "shear", "bend", "sew", "body", *CONTACT)
VOTES = ("before", "during", "mixed")


def classify(stages, hits):
    if (
        len(stages) != len(hits)
        or tuple(stages[-2:]) != CONTACT
        or stages[0] != "start"
        or hits[0]
        or not hits[-1]
    ):
        raise ValueError("Invalid transition window")
    onset = {}
    for p in sorted(hits[-1]):
        j = max(i for i, v in enumerate(hits) if p not in v)
        onset[p] = stages[j + 1]
    before = sum(s not in CONTACT for s in onset.values())
    vote = "before" if before == len(onset) else ("during" if not before else "mixed")
    return {
        "vote": vote,
        "entry": len(hits[-3]),
        "resolved": len(hits[-3] - hits[-1]),
        "terminal": len(onset),
        "stages": list(stages),
        "hits": [[list(p) for p in sorted(v)] for v in hits],
        "onset": [[i, j, k] for (i, j), k in onset.items()],
    }


def remote(x, faces, nodes):
    hit = np.asarray(detect(x, faces), dtype=int).reshape(-1, 2)
    pairs = hit[nonlocal_hits(faces, nodes, hit)]
    result = {tuple(sorted(p)) for p in pairs.tolist()}
    if len(result) != len(pairs):
        raise ValueError("Duplicate intersection")
    return result


def observe(mesh, body, cfg, history, prior):
    end = next(r["frame"] for r in prior if r["remote"])
    cfg = replace(cfg, frame_cap=end + 1)
    cs = xpbd.build_constraints(mesh, cfg)
    np.testing.assert_array_equal(cs.faces, mesh.faces)
    stages = ["start", "integrate"]
    stages.extend(k for k in STAGES[1:5] if len(getattr(cs, k + "_idx")))
    stages += (["body"] if body is not None else []) + list(CONTACT)
    if "sew" not in stages or history.shape != (40, *mesh.x.shape):
        raise ValueError("Wrong control")
    wp = xpbd_warp.wp
    launch = wp.launch
    sub = 0
    frames = 0
    event = None
    saved = []
    last = None

    def intersect(x):
        return remote(x, mesh.faces, cs.node)

    def intercept(kernel, *args, **kwargs):
        nonlocal event, sub, last
        if event is not None:
            return launch(kernel, *args, **kwargs)
        result = launch(kernel, *args, **kwargs)
        if kernel in (xpbd_warp.k_solve_distance, xpbd_warp.k_solve_bend):
            key = stages[len(saved)]
            elements = getattr(cs, key + "_idx")
            if (kernel is xpbd_warp.k_solve_bend) != (key == "bend") or args[0] != len(
                elements
            ):
                raise ValueError("Wrong constraint group")
            if sub == 0:
                for j, v in enumerate(elements.T):
                    np.testing.assert_array_equal(args[1][2 + j].numpy(), v)
        if kernel is xpbd_warp.k_self_vertex_triangle and stages[len(saved)] != "vt":
            raise ValueError("Wrong face step")
        if kernel is xpbd_warp.k_self_vertex_vertex and stages[len(saved)] != "vv":
            raise ValueError("Wrong vertex step")
        if kernel not in (
            xpbd_warp.k_integrate,
            xpbd_warp.k_body_collision,
            xpbd_warp.k_apply_deltas,
            xpbd_warp.k_update_velocity,
        ):
            return result
        n, params = args
        x = params[0]
        if not x.device.is_cpu or n != len(cs.node):
            raise ValueError("Unexpected launch")
        xyz = x.numpy().astype(float) * 1000
        if kernel is xpbd_warp.k_integrate:
            if saved:
                raise ValueError("Step order")
            start = params[-1].numpy().astype(float) * 1000
            if last is None:
                if intersect(start):
                    raise ValueError("Intersecting rounded start")
            else:
                np.testing.assert_array_equal(start, last)
            saved.append(start)
        if kernel is xpbd_warp.k_update_velocity:
            if len(saved) != len(stages):
                raise ValueError("Changed stage count")
            np.testing.assert_array_equal(saved[-1], xyz)
            pairs = intersect(xyz)
            if pairs:
                trace = [intersect(t) for t in saved[:-1]] + [pairs]
                event = {
                    "frame": sub // 10,
                    "substep": sub % 10,
                    **classify(stages, trace),
                }
            sub += 1
            last = xyz
            saved.clear()
        else:
            expected = stages[len(saved)]
            if (kernel is xpbd_warp.k_body_collision) != (expected == "body"):
                raise ValueError("Wrong body step")
            saved.append(xyz)
        return result

    def verify(f, x, info):
        nonlocal frames
        if f != frames:
            raise ValueError("Frame order")
        np.testing.assert_array_equal(x, history[f])
        if f == end and len(intersect(x)) != prior[f]["remote"]:
            raise ValueError("Archive hit count")
        frames += 1
        return False

    with patch.object(wp, "launch", intercept):
        res = xpbd.simulate(mesh, body, cfg, callback=verify)
    if (
        wp.launch is not launch
        or res.meta["stopped_by"] != "frame_cap"
        or frames != end + 1
        or event is None
    ):
        raise ValueError("Incomplete replay")
    return {"first_frame": end, "checked": frames, **event}


def tables(rows):
    if len(rows) != 6:
        raise ValueError("Unexpected support")
    counts = []
    stages = []
    for arm in ARMS:
        group = [r[arm] for r in rows]
        votes = Counter(r["vote"] for r in group)
        counts.append(
            {
                "arm": arm,
                "source": 7,
                "excluded": 1,
                "n": 6,
                **{s: votes[s] for s in VOTES},
                "earlier_frame": sum(r["frame"] < r["first_frame"] for r in group),
                "same_vote": sum(r["both"]["vote"] == r["sew"]["vote"] for r in rows),
                **{
                    s: sum(r[s] for r in group)
                    for s in ("entry", "resolved", "terminal")
                },
                "inspect_survivors": int(votes["before"] >= 4),
                "inspect_corrections": int(votes["during"] >= 4),
            }
        )
        for k in STAGES:
            num = [sum(o[-1] == k for o in r["onset"]) for r in group]
            stages.append(
                {
                    "arm": arm,
                    "stage": k,
                    "designs": sum(n > 0 for n in num),
                    "pairs": sum(num),
                }
            )
    return {"subtrace_counts.csv": counts, "subtrace_stages.csv": stages}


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
    out = root / "trace_substeps"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "input": FORCE,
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
                row[arm] = observe(
                    mesh, body if arm == "both" else None, cfg, z["history"], r[arm]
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

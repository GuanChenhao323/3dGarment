"""Compare autonomous prefix corrections over forty gravity-free frames."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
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

from experiments.assembly import crossing_update as cross
from experiments.assembly import edge_substep as e
from experiments.assembly import swept_pair as sweep
from experiments.assembly import trace_substeps as trace
from sewable.pipeline import xpbd, xpbd_warp
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata

SPEC = Path("docs/edge-prefix.md")
PARENT = "d37a25c33a791f345632f13d544353225b14b15a7d02fd5b097cb53d47aa01ad"


def play(mesh, body, cfg, mode):
    wp = xpbd_warp.wp
    launch = wp.launch
    cs = xpbd.build_constraints(mesh, cfg)
    index = -1
    first = 400
    immediate = set()
    last = None
    failure = {}
    frames = []
    prefixes = []
    events = []

    def hits(x):
        return trace.remote(x, mesh.faces, cs.node)

    def intercept(kernel, *args, **kw):
        nonlocal first, index, immediate, last, failure
        result = launch(kernel, *args, **kw)
        if kernel is xpbd_warp.k_integrate:
            index += 1
        if first != 400:
            return result
        p = args[1]
        if kernel is xpbd_warp.k_integrate:
            x = p[0].numpy().astype(float) * 1000
            start = p[-1].numpy().astype(float) * 1000
            if last is None:
                if hits(start):
                    raise ValueError("Unclear start")
            else:
                np.testing.assert_array_equal(last, start)
            prefixes.append(sha256(start.tobytes() + x.tobytes()).hexdigest())
            immediate = hits(x)
            if immediate:
                edges, types = e.select(start, x, mesh.faces, immediate)
                y, cap, motion = e.apply(
                    mode,
                    start,
                    x,
                    p[2].numpy().astype(float),
                    edges,
                    cfg.self_thickness_mm,
                )
                if motion:
                    p[0].assign((y * 0.001).astype(np.float32))
                immediate = hits(p[0].numpy().astype(float) * 1000)
                events.append(
                    {
                        "step": index,
                        "motion": motion,
                        "cap": cap,
                        "edges": len(edges),
                        "types": types,
                    }
                )
        if kernel is xpbd_warp.k_update_velocity:
            last = p[0].numpy().astype(float) * 1000
            pairs = hits(last)
            if pairs:
                first = index
                failure = {
                    "pairs": e.as_list(pairs),
                    "present": len(pairs & immediate),
                    "later": len(pairs - immediate),
                }
        return result

    def check(f, x, info):
        if f != len(frames) or not np.isfinite(x).all() or index != 10 * f + 9:
            raise ValueError("Unexpected frame")
        frames.append(
            {
                "sha": sha256(x.tobytes()).hexdigest(),
                "n": len(hits(x)),
                "gap": float(np.mean(xpbd.seam_alignment(x, mesh)[0])),
            }
        )
        return False

    with patch.object(wp, "launch", intercept):
        res = xpbd.simulate(mesh, body, replace(cfg, frame_cap=40), callback=check)
    if (
        res.meta["stopped_by"] != "frame_cap"
        or len(frames) != 40
        or wp.launch is not launch
        or len(prefixes) != min(400, first + 1)
        or any(f["n"] for f in frames[: first // 10])
    ):
        raise ValueError("Incomplete or inconsistent trajectory")
    return {
        "first": first,
        "frames": frames,
        "events": events,
        "prefixes": prefixes,
        "failure": failure,
    }


def probe(mesh, body, cfg, expected, history, prior):
    rows = {mode: play(mesh, body, cfg, mode) for mode in e.MODES}
    base = rows["base"]
    if (
        base["first"] != 10 * expected["frame"] + expected["substep"]
        or base["failure"]["pairs"] != expected["hits"][-1]
    ):
        raise ValueError("Changed original failure")
    for frame, x, record in zip(base["frames"], history, prior, strict=True):
        if (
            frame["sha"] != sha256(x.tobytes()).hexdigest()
            or frame["n"] != record["remote"]
            or round(frame["gap"] * 1000) != record["gap_um"]
        ):
            raise ValueError("Archive mismatch")
    for row in rows.values():
        t = next((z["step"] for z in row["events"] if z["motion"]), 400)
        if (
            row["prefixes"][: t + 1] != base["prefixes"][: t + 1]
            or row["frames"][: t // 10] != base["frames"][: t // 10]
        ):
            raise ValueError("Difference before intervention")
    return rows


def status(delay, gap):
    if delay < 0:
        return "earlier"
    if delay == 0:
        return "same"
    if delay < 10:
        return "short"
    return "gap" if gap > 0.1 else "meaningful"


def tables(rows):
    if len(rows) != 6:
        raise ValueError("Wrong cohort")
    summary = []
    for mode in e.MODES:
        counts = Counter()
        for r in rows:
            b = r["base"]
            p = r[mode]
            delta = p["first"] - b["first"]
            frames = p["frames"]
            gap = frames[-1]["gap"] - b["frames"][-1]["gap"]
            counts[status(delta, gap)] += 1
            counts.update(
                clear_steps=p["first"],
                censored=int(p["first"] == 400),
                affected=sum(z["n"] > 0 for z in frames),
                final=int(frames[-1]["n"] > 0),
                final_pairs=frames[-1]["n"],
                moves=sum(z["motion"] > 0 for z in p["events"]),
                present=p["failure"].get("present", 0),
                later=p["failure"].get("later", 0),
                gap_over=int(gap > 0.1),
                delay=delta,
            )
        summary.append(
            {
                "mode": mode,
                "n": 6,
                **{
                    k: counts[k]
                    for k in (
                        "clear_steps",
                        "delay",
                        "censored",
                        "earlier",
                        "same",
                        "short",
                        "gap",
                        "meaningful",
                        "moves",
                        "present",
                        "later",
                        "affected",
                        "final",
                        "final_pairs",
                        "gap_over",
                    )
                },
            }
        )
    b = summary[0]
    for r in summary:
        r["eligible"] = int(
            r["meaningful"] >= 3
            and not r["earlier"]
            and r["affected"] <= b["affected"]
            and r["final"] <= b["final"]
        )
    return {"edge_prefix.csv": summary}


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
        digest(folder / "all/done.json") != cross.TRACE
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
    source = root / "edge_substep"
    manifest = read(source / "all/done.json")
    proof = read(source / "protocol.json")
    if (
        digest(source / "all/done.json") != PARENT
        or digest(source / "protocol.json") != manifest["source"]
        or proof["code"] != digest(Path(e.__file__))
        or proof["crossing"] != digest(Path(cross.__file__))
        or proof["trace"] != cross.TRACE
        or proof["geometry"] != digest(Path(sweep.__file__))
        or proof["spec"] != digest(e.SPEC)
        or any(digest(source / k) != v for k, v in manifest["files"].items())
    ):
        raise ValueError("Crossing archive drift")
    responses = read(source / "results.json")
    if [r["rank"] for r in responses] != [r["rank"] for r in original]:
        raise ValueError("Crossing order")
    out = root / "edge_prefix"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "geometry": digest(Path(sweep.__file__)),
        "substep": PARENT,
        "edge": digest(Path(e.__file__)),
        "crossing": digest(Path(cross.__file__)),
        "input": FORCE,
        "trace": cross.TRACE,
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
        with np.load(src / f"{j:02d}_both.npz", allow_pickle=False) as z:
            row = probe(
                mesh, body, cfg, original[len(rows)]["both"], z["history"], r["both"]
            )
        rows.append({"rank": i, **row})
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

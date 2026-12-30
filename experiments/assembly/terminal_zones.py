"""Measure final position corrections on the archived initial sewing phase."""

import argparse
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

from experiments.assembly import edge_prefix as prefix
from experiments.assembly import trace_substeps as trace
from sewable.pipeline import xpbd, xpbd_warp
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata

SPEC = Path("docs/terminal-zones.md")
PARENT = "b14f494e5721e69685374499a3e5463ea0f4b33c325fff2b8e19e4c236e3ec3c"
MODES = ("original", "restore", "rigid")


def fit(x, y, inv):
    """Return the mass-weighted closest rigid image of x. Coordinates use row vectors."""
    if np.any(inv <= 0):
        return x.copy()
    weights = 1.0 / inv.astype(float)
    a = np.average(x, axis=0, weights=weights)
    b = np.average(y, axis=0, weights=weights)
    u, _, vt = np.linalg.svd(((x - a) * weights[:, None]).T @ (y - b))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return ((x - a) @ (u @ vt) + b).astype(x.dtype)


def merge(zones, faces, pairs):
    """Propagate previous zone membership and any local freeze to the expanded component."""
    groups = list(zones)
    for i, j in sorted(pairs):
        union = frozenset(map(int, faces[[i, j]].ravel()))
        keep = []
        freeze = any(union <= old for old, _ in zones)
        for old, fixed in groups:
            if old.isdisjoint(union):
                keep.append((old, fixed))
            else:
                freeze = freeze or fixed
                union = union | old
        groups = keep + [(union, freeze)]
    return groups


def resolve(mode, start, proposal, inv, faces, pairs, hits):
    if mode not in MODES[1:]:
        raise ValueError("Unknown contact response")
    zones = []
    x = proposal.copy()
    for n in range(1, 9):
        # A conflict is persistent only when confined to a zone from a previous round.
        previous = zones
        zones = merge(previous, faces, pairs)
        for members, freeze in zones:
            ids = sorted(members)
            if mode == "restore" or freeze:
                x[ids] = start[ids]
            else:
                x[ids] = fit(start[ids], proposal[ids], inv[ids])
        pairs = hits(x)
        if not pairs:
            return (
                x,
                n,
                int(
                    sum(len(z) for z, _ in zones) == len(x) and np.array_equal(x, start)
                ),
            )
    if hits(start):
        raise ValueError("Unclear fallback")
    return start.copy(), 8, 1


def play(mesh, body, cfg, mode):
    wp = xpbd_warp.wp
    launch = wp.launch
    cs = xpbd.build_constraints(mesh, cfg)
    edges = mesh.edges()

    def lengths(x):
        return np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)

    rest = lengths(mesh.rest_2d)
    frames = []
    steps = []
    last = None

    def hits(x):
        return trace.remote(x.astype(float) * 1000, mesh.faces, cs.node)

    def intercept(kernel, *args, **kwargs):
        nonlocal last
        if kernel is not xpbd_warp.k_update_velocity:
            return launch(kernel, *args, **kwargs)
        position, origin, pinned, w, _, _ = args[1]
        start = origin.numpy().copy()
        if last is None:
            if hits(start):
                raise ValueError("Initial intersection")
        else:
            np.testing.assert_array_equal(last, start)
        inv = w.numpy()
        proposed = position.numpy().copy()
        proposed[inv == 0] = pinned.numpy()[inv == 0]
        if not np.isfinite(proposed).all():
            raise ValueError("Nonfinite proposal")
        before = hits(proposed)
        x = proposed
        loops = whole = 0
        if before and mode != "original":
            x, loops, whole = resolve(
                mode, start, proposed, inv, mesh.faces, before, hits
            )
            position.assign(x)
        result = launch(kernel, *args, **kwargs)
        last = position.numpy().copy()
        np.testing.assert_array_equal(last, x)
        steps.append(
            {
                "start": sha256(start.tobytes()).hexdigest(),
                "proposal": sha256(proposed.tobytes()).hexdigest(),
                "before": len(before),
                "after": len(before) if mode == "original" else 0,
                "moved": int(np.count_nonzero(np.any(x != proposed, axis=1))),
                "whole": whole,
                "rounds": loops,
            }
        )
        return result

    def record(f, x, info):
        if f != len(frames) or len(steps) != 10 * (f + 1):
            raise ValueError("Frame order")
        pairs = trace.remote(x, mesh.faces, cs.node)
        if len(pairs) != steps[-1]["after"]:
            raise ValueError("Endpoint check changed")
        gaps, peak = xpbd.seam_alignment(x, mesh)
        frames.append(
            {
                "sha": sha256(x.tobytes()).hexdigest(),
                "n": len(pairs),
                "gap": float(np.mean(gaps)),
                "peak": float(np.max(peak)),
                "strain": float(
                    np.percentile(np.abs(lengths(x) / np.maximum(rest, 1e-9) - 1), 95)
                ),
                "depth": max(0.0, float(-np.min(body.sdf(x)))),
            }
        )
        return False

    with patch.object(wp, "launch", intercept):
        res = xpbd.simulate(mesh, body, replace(cfg, frame_cap=40), callback=record)
    if (
        len(steps) != 400
        or len(frames) != 40
        or res.meta["stopped_by"] != "frame_cap"
        or wp.launch is not launch
    ):
        raise ValueError("Incomplete simulation")
    print("finished", mode, flush=True)
    return {"steps": steps, "frames": frames}


def probe(mesh, body, cfg, expected, history, prior):
    rows = {mode: play(mesh, body, cfg, mode) for mode in MODES}
    base = rows["original"]
    for frame, x, record in zip(base["frames"], history, prior, strict=True):
        if (
            frame["sha"] != sha256(x.tobytes()).hexdigest()
            or frame["n"] != record["remote"]
            or round(frame["gap"] * 1000) != record["gap_um"]
        ):
            raise ValueError("Archive mismatch")
    j = expected["base"]["first"]
    if next(i for i, s in enumerate(base["steps"]) if s["before"]) != j:
        raise ValueError("Original onset changed")
    for mode in MODES[1:]:
        state = rows[mode]["steps"]
        if state[:j] != base["steps"][:j] or any(
            state[j][k] != base["steps"][j][k] for k in ("start", "proposal", "before")
        ):
            raise ValueError("Difference before intervention")
    return rows


def checks(r, b):
    v = r["frames"][-1]
    u = b["frames"][-1]
    return {
        "clear": not any(s["after"] for s in r["steps"]),
        "local": not any(s["whole"] for s in r["steps"]),
        "gap_ok": v["gap"] <= u["gap"] + 0.1,
        "strain_ok": v["strain"] <= u["strain"] + 0.01,
        "body_ok": v["depth"] <= u["depth"] + 1,
    }


def tables(rows):
    if len(rows) != 6:
        raise ValueError("Wrong sample")
    summary = []
    failures = []
    for mode in MODES:
        selected = [r[mode] for r in rows]
        steps = [s for r in selected for s in r["steps"]]
        final = [r["frames"][-1] for r in selected]
        flags = [checks(r[mode], r["original"]) for r in rows]
        qualified = sum(all(f.values()) for f in flags)

        def total(key, scale, final=final):
            return round(scale * sum(x[key] for x in final))

        summary.append(
            {
                "method": mode,
                "cases": len(rows),
                "proposed_hits": sum(bool(s["before"]) for s in steps),
                "modified": sum(bool(s["moved"]) for s in steps),
                "vertex_updates": sum(s["moved"] for s in steps),
                "fallback": sum(s["whole"] for s in steps),
                "clear_steps": sum(not s["after"] for s in steps),
                "affected_frames": sum(
                    bool(f["n"]) for r in selected for f in r["frames"]
                ),
                "final_pairs": sum(f["n"] for f in final),
                "sum_gap_um": total("gap", 1000),
                "sum_peak_um": total("peak", 1000),
                "sum_strain_ppm": total("strain", 1e6),
                "sum_depth_um": total("depth", 1000),
                **{k: sum(f[k] for f in flags) for k in flags[0]},
                "qualified": qualified,
                "eligible": int(qualified >= 4 and all(f["local"] for f in flags)),
            }
        )
        for k, scale, limit in (
            ("gap", 1000, 0.1),
            ("peak", 1000, None),
            ("strain", 1e6, 0.01),
            ("depth", 1000, 1),
        ):
            diff = [
                r[mode]["frames"][-1][k] - r["original"]["frames"][-1][k] for r in rows
            ]
            failures.append(
                {
                    "method": mode,
                    "metric": k,
                    "scale": int(scale),
                    "min_change": round(min(diff) * scale),
                    "median_change": round(float(np.median(diff)) * scale),
                    "max_change": round(max(diff) * scale),
                    "over": sum(x > limit for x in diff) if limit is not None else -1,
                }
            )
    return {"terminal_zones.csv": summary, "terminal_changes.csv": failures}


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
    folder = root / "edge_prefix"
    previous = read(folder / "all/done.json")
    prior = read(folder / "protocol.json")
    if (
        digest(folder / "all/done.json") != PARENT
        or previous["source"] != digest(folder / "protocol.json")
        or prior["code"] != digest(Path(prefix.__file__))
        or prior["input"] != FORCE
        or prior["solver"] != digest(Path(xpbd_warp.__file__))
        or any(digest(folder / k) != v for k, v in previous["files"].items())
    ):
        raise ValueError("Original prefix drift")
    original = read(folder / "results.json")
    if [r["rank"] for r in original] != [r["rank"] for _, r in selected]:
        raise ValueError("Original order")
    out = root / "terminal_zones"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "input": FORCE,
        "prefix": PARENT,
        "trace": digest(Path(trace.__file__)),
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
            row = probe(mesh, body, cfg, original[len(rows)], z["history"], r["both"])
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

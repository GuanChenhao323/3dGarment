"""Compare a single mass-weighted edge response with local restoration in CPU replays."""

import argparse
from collections import Counter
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
from experiments.assembly import swept_pair as sweep
from experiments.assembly import trace_substeps as trace
from sewable.pipeline import xpbd, xpbd_warp
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata

SPEC = Path("docs/edge-substep.md")
PARENT = "9de2aa6eb008898d1b4288da160dafce51848dad6ab358ba55cc6ba4e0b9230f"
ARMS = trace.ARMS
MODES = ("base", "restore", "project")


def select(start, x, faces, hits):
    edges = {}
    counts = Counter()
    for p in sorted(hits):
        ids = faces[list(p)].ravel()
        event = sweep.classify(start[ids], x[ids], cross.intersects)
        counts[event["type"]] += 1
        if event["type"] != "ee":
            continue
        key = tuple(sorted(tuple(sorted(map(int, ids[event[k]]))) for k in ("a", "b")))
        t = event["time"]
        if abs(edges.setdefault(key, t) - t) > 1e-12:
            raise ValueError("Contact time disagreement")
    return edges, dict(counts)


def response(start, x, w, t, thickness):
    # Four endpoints at impact, in mm. Positive signed gap on the incoming side.
    a, b, c, d = start + t * (x - start)
    u, v = b - a, d - c
    n = np.cross(u, v)
    n /= np.linalg.norm(n)
    (s, r), _, rank, _ = np.linalg.lstsq(np.column_stack((u, -v)), c - a, rcond=None)
    if rank != 2 or not (0 < s < 1 and 0 < r < 1):
        raise ValueError("Non-interior crossing")
    g = np.array([1 - s, s, r - 1, -r])
    if np.linalg.norm(g @ (start + t * (x - start))) > 1e-8:
        raise ValueError("Missed crossing")
    rate = g @ (x - start) @ n
    if not abs(rate) > 0:
        raise ValueError("Non-transverse contact")
    if rate > 0:
        n = -n
    den = (g * g) @ w
    if den == 0:
        return np.zeros_like(x)
    return np.outer(w * g, n) * (max(0.0, thickness - g @ x @ n) / den)


def apply(mode, start, x, w, edges, thickness):
    if mode not in MODES or not thickness > 0 or np.any(w < 0):
        raise ValueError("Invalid projection")
    ids = sorted({v for pair in edges for edge in pair for v in edge})
    cap = float(np.linalg.norm((x - start)[ids], axis=1).max(initial=0))
    y = x.copy()
    if mode == "restore":
        y[ids] = start[ids]
    if mode == "project":
        delta = np.zeros_like(x)
        count = np.zeros(len(x), int)
        for key, t in sorted(edges.items()):
            i = list(key[0] + key[1])
            delta[i] += response(start[i], x[i], w[i], t, thickness)
            count[i] += 1
        delta /= np.maximum(count, 1)[:, None]
        length = np.linalg.norm(delta, axis=1)
        mask = length > cap
        delta[mask] *= (cap / length[mask])[:, None]
        y += delta
    y[w == 0] = x[w == 0]
    motion = float(np.linalg.norm(y - x, axis=1).max())
    if not np.isfinite(y).all() or motion > cap + 1e-9:
        raise ValueError("Motion budget")
    return y, cap, motion


class StopReplay(Exception):
    pass


def as_list(pairs):
    return [list(p) for p in sorted(pairs)]


def run_one(mesh, body, cfg, expected, mode):
    cs = xpbd.build_constraints(mesh, cfg)
    wp = xpbd_warp.wp
    launch = wp.launch
    index = -1
    active = 10 * expected["frame"] + expected["substep"]
    audit = {}

    def hits(z):
        return trace.remote(z, mesh.faces, cs.node)

    def intercept(kernel, *args, **kw):
        nonlocal index
        result = launch(kernel, *args, **kw)
        if kernel is xpbd_warp.k_integrate:
            index += 1
        if index != active:
            return result
        p = args[1]
        if kernel is xpbd_warp.k_integrate:
            x = p[0].numpy().astype(float) * 1000
            start = p[-1].numpy().astype(float) * 1000
            w = p[2].numpy().astype(float)
            pairs = hits(x)
            if hits(start) or as_list(pairs) != expected["hits"][1]:
                raise ValueError("Changed prefix")
            edges, types = select(start, x, mesh.faces, pairs)
            y, cap, motion = apply(mode, start, x, w, edges, cfg.self_thickness_mm)
            if mode != "base":
                p[0].assign((y * 0.001).astype(np.float32))
            after = p[0].numpy().astype(float) * 1000
            if mode == "base":
                np.testing.assert_array_equal(after, x)
            np.testing.assert_array_equal(
                after[np.all(y == x, axis=1)], x[np.all(y == x, axis=1)]
            )
            audit.update(
                prefix=sha256(start.tobytes() + x.tobytes() + w.tobytes()).hexdigest(),
                types=types,
                edges=len(edges),
                cap=cap,
                motion=motion,
                immediate=as_list(hits(after)),
            )
        if kernel is xpbd_warp.k_update_velocity:
            z = p[0].numpy().astype(float) * 1000
            audit.update(
                terminal=as_list(hits(z)),
                gap=float(np.mean(xpbd.seam_alignment(z, mesh)[0])),
            )
            raise StopReplay
        return result

    with patch.object(wp, "launch", intercept):
        try:
            xpbd.simulate(mesh, body, cfg)
        except StopReplay:
            pass
    if (
        "terminal" not in audit
        or "prefix" not in audit
        or wp.launch is not launch
        or not np.isfinite(audit["gap"])
    ):
        raise ValueError("Incomplete substep")
    return audit


def pairs(rows):
    return set(map(tuple, rows))


def score(base, row, target):
    old = pairs(base["terminal"])
    now = pairs(row["terminal"])
    mid = pairs(row["immediate"])
    prev = pairs(base["immediate"])
    if not target <= old & prev:
        raise ValueError("Unexpected targets")
    gap = row["gap"] - base["gap"]
    return {
        "removed": len(old - now),
        "added": len(now - old),
        "end": len(now),
        "clear": int(not now),
        "target": len(target),
        "immediate_left": len(target & mid),
        "immediate_new": len(mid - prev),
        "recurrence": len((target - mid) & now),
        "left": len(target & now),
        "other_left": len((old - target) & now),
        "seam_over": int(gap > 0.1),
        "clean": int(bool(target) and not target & now and now <= old and gap <= 0.1),
        "gap_um": round(gap * 1000, 5),
        "motion_um": round(row["motion"] * 1000, 5),
    }


def probe(mesh, body, cfg, expected, prior):
    rows = {mode: run_one(mesh, body, cfg, expected, mode) for mode in MODES}
    base = rows["base"]
    if (
        base["terminal"] != expected["hits"][-1]
        or base["immediate"] != expected["hits"][1]
    ):
        raise ValueError("Terminal baseline drift")
    target = {
        tuple(p["pair"]) for p in prior if p["terminal"] and p["onset"] == "integrate"
    }
    for row in rows.values():
        if any(base[k] != row[k] for k in ("prefix", "types", "edges", "cap")):
            raise ValueError("Different interventions")
        row["score"] = score(base, row, target)
    return rows


def tables(rows):
    if len(rows) != 6:
        raise ValueError("Incomplete population")
    out = []
    for arm in ARMS:
        for mode in MODES:
            sub = [r[arm][mode] for r in rows]
            scores = [s["score"] for s in sub]
            metrics = {
                k: sum(s[k] for s in scores) for k in scores[0] if not k.endswith("_um")
            }
            if (
                metrics["target"] != (9 if arm == "both" else 7)
                or sum(s["target"] > 0 for s in scores) != 5
            ):
                raise ValueError("Changed target count")
            out.append(
                dict(
                    arm=arm,
                    mode=mode,
                    n=6,
                    **{
                        k: sum(s["types"].get(k, 0) for s in sub)
                        for k in ("ee", "vf", "uncertain")
                    },
                    edges=sum(s["edges"] for s in sub),
                    **metrics,
                    max_gap_change_um=round(max(s["gap_um"] for s in scores), 3),
                    max_motion_um=round(max(s["motion_um"] for s in scores), 3),
                    eligible=int(metrics["clean"] >= 3 and metrics["added"] == 0),
                )
            )
    return {"edge_substep.csv": out}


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
    source = root / "swept_pairs"
    manifest = read(source / "all/done.json")
    proof = read(source / "protocol.json")
    if (
        digest(source / "all/done.json") != PARENT
        or digest(source / "protocol.json") != manifest["source"]
        or proof["code"] != digest(Path(cross.__file__))
        or proof["trace"] != cross.TRACE
        or proof["geometry"] != digest(Path(sweep.__file__))
        or proof["spec"] != digest(cross.SPEC)
        or any(digest(source / k) != v for k, v in manifest["files"].items())
    ):
        raise ValueError("Crossing archive drift")
    responses = read(source / "results.json")
    if [r["rank"] for r in responses] != [r["rank"] for r in original]:
        raise ValueError("Crossing order")
    out = root / "edge_substep"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "geometry": digest(Path(sweep.__file__)),
        "sweep": PARENT,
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
        row = {"rank": i}
        for arm in ARMS:
            row[arm] = probe(
                mesh,
                body if arm == "both" else None,
                cfg,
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

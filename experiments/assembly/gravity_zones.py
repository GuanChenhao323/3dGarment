"""Replay correction through gravity on each paired generated placement, retaining every initial failure."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from audit_assembly_openings import bottom, describe, highest
from predict_stitch_program import digest, read, record_json

from experiments.assembly import generated_zones as g
from experiments.assembly import terminal_zones as z
from experiments.assembly.check_generated_zones import audit

PLAN = Path("docs/gravity-zones.md")
PARENT = "6f158c64fa03cc55645300e8bdb4d8e3a91350a594665b3135edb5e82aa557c8"


class Filter:
    def __init__(self, prior):
        self.prior = prior
        self.steps = []
        self.frames = []

    def hits(self, x):
        return z.trace.remote(x.astype(float) * 1000, self.cs.faces, self.cs.node)

    def initialize(self, cs, x):
        self.cs = cs
        self.inv = cs.inv_mass.astype(np.float32)
        self.start = x.astype(np.float32)
        if np.any(self.inv <= 0) or self.hits(self.start):
            raise ValueError("Unexpected initialization")
        return x

    def accept(self, proposal):
        j = len(self.steps)
        if not np.isfinite(proposal).all():
            raise FloatingPointError("Nonfinite proposal")
        pairs = self.hits(proposal)
        x = proposal
        n = whole = 0
        if pairs:
            x, n, whole = z.resolve(
                "rigid", self.start, proposal, self.inv, self.cs.faces, pairs, self.hits
            )
        step = {
            "start": sha256(self.start.tobytes()).hexdigest(),
            "proposal": sha256(proposal.tobytes()).hexdigest(),
            "before": len(pairs),
            "after": 0,
            "moved": int(np.count_nonzero(np.any(x != proposal, axis=1))),
            "whole": whole,
            "rounds": n,
        }
        if j < 400 and step != self.prior["steps"][j]:
            raise ValueError("Prefix step changed")
        self.steps.append(step)
        self.start = x.copy()
        return x

    def record(self, f, x, info):
        if len(self.steps) != 10 * (f + 1) or f != len(self.frames):
            raise ValueError("Frame correspondence")
        np.testing.assert_array_equal(x, self.start.astype(float) * 1000)
        h = sha256(x.tobytes()).hexdigest()
        if f < 40 and h != self.prior["frames"][f]["sha"]:
            raise ValueError("Frame replay changed")
        self.frames.append(h)
        if f in (39, 119, 239):
            print("frame", f, flush=True)
        return False


def measure(x, mesh, body, cs, loop, converged):
    opening = describe(x, loop, bottom(body))
    gaps, peak = z.xpbd.seam_alignment(x, mesh)
    edges = mesh.edges()

    def lengths(v):
        return np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)

    strain = np.abs(lengths(x) / np.maximum(lengths(mesh.rest_2d), 1e-9) - 1)
    return {
        "converged": bool(converged),
        "below": bool(opening["below"]),
        "retained": bool(opening["turns"]) and opening["height"] >= 940.0,
        "pairs": len(z.trace.remote(x, mesh.faces, cs.node)),
        "gap": float(np.mean(gaps)),
        "peak": float(np.max(peak)),
        "strain": float(np.percentile(strain, 95)),
        "depth": max(0.0, float(-np.min(body.sdf(x)))),
    }


def trial(obj, body, cfg, path, prior, receipt, out, stamp):
    if digest(path) != receipt:
        raise ValueError("Original motion changed")
    proof = read(path.parent / "audit.json")["xpbd"]
    if proof["sha256"] != receipt or proof["stopped_by"] != "frame_cap":
        raise ValueError("Original receipt drift")
    mesh = z.mesh_pattern(obj, 25, use_triangle=True)
    mesh.x = z.place_metadata(mesh, obj)
    cs = z.xpbd.build_constraints(mesh, cfg)
    groups, _, _ = highest(mesh, cs.node, mesh.x)
    with np.load(path, allow_pickle=False) as old:
        for k, v in (("start", mesh.x), ("faces", mesh.faces), ("rest", mesh.rest_2d)):
            np.testing.assert_array_equal(old[k], v)
        base = measure(old["final"], mesh, body, cs, groups, proof["converged"])
    initial = len(z.trace.remote(mesh.x, mesh.faces, cs.node))
    if initial != prior["initial"]:
        raise ValueError("Inconsistent placement")
    common = {"study": stamp, "source": receipt, "initial": initial, "base": base}
    record = out.with_suffix(".json")
    if record.exists():
        prev = read(record)
        if any(prev[k] != v for k, v in common.items()):
            raise ValueError("Stale checkpoint")
        if prev.get("archive"):
            if digest(out) != prev["archive"]:
                raise ValueError("Trajectory changed")
            with np.load(out, allow_pickle=False) as old:
                if (
                    measure(
                        old["final"], mesh, body, cs, groups, prev["final"]["converged"]
                    )
                    != prev["final"]
                ):
                    raise ValueError("Final metrics changed")
        return prev
    if initial:
        record_json(record, common)
        return common
    filt = Filter(prior["rigid"])
    try:
        result = z.xpbd_warp.simulate_warp(
            mesh,
            body,
            replace(cfg, time_cap_s=3600.0),
            callback=filt.record,
            step_filter=filt,
        )
    except (FloatingPointError, np.linalg.LinAlgError) as exc:
        row = {**common, "failure": type(exc).__name__}
    else:
        if result.meta["stopped_by"] != "frame_cap" or len(filt.steps) != 2400:
            row = {**common, "failure": result.meta["stopped_by"]}
        else:
            final = measure(result.final, mesh, body, cs, groups, result.converged)
            if final["pairs"] or len(filt.frames) != 240:
                raise ValueError("Unexpected final state")
            if out.exists():
                raise ValueError("Unexpected trajectory")
            with out.open("xb") as f:
                np.savez_compressed(
                    f,
                    final=result.final,
                    history=np.array(result.positions),
                    frames=np.array(result.frames),
                )
            row = {
                **common,
                "final": final,
                "steps": filt.steps,
                "frames": filt.frames,
                "archive": digest(out),
            }
    record_json(record, row)
    return row


def classify(r, m):
    if "final" not in r or r["initial"]:
        return (False, False, False)
    a, b = r[m], r["base"]
    ok = (
        a["converged"]
        and not a["pairs"]
        and a["retained"]
        and (m == "base" or not any(s["whole"] for s in r["steps"]))
    )
    safe = ok and all(
        a[k] <= b[k] + lim
        for k, lim in (("gap", 0.1), ("strain", 0.01), ("depth", 1.0))
    )
    return ok, safe, safe and a["peak"] <= 3


def tables(rows):
    if len(rows) != 7:
        raise ValueError("Incomplete pairing")
    total = []
    changes = []
    for group in (*g.ARMS, "verified", "unverified"):
        records = [
            r[
                group
                if group in g.ARMS
                else r["winner"]
                if group == "verified"
                else g.ARMS[1 - g.ARMS.index(r["winner"])]
            ]
            for r in rows
        ]
        valid = [r for r in records if "final" in r]
        for m in ("base", "final"):
            samples = [r[m] for r in valid]
            flags = [classify(r, m) for r in records]
            total.append(
                {
                    "group": group,
                    "method": m,
                    "n": len(records),
                    "initial": sum(bool(r["initial"]) for r in records),
                    "failed": sum("failure" in r for r in records),
                    "comparable": len(valid),
                    "converged": sum(a["converged"] for a in samples),
                    "clear": sum(not a["pairs"] for a in samples),
                    "retained": sum(a["retained"] for a in samples),
                    "fallen": sum(a["below"] for a in samples),
                    "peak_ok": sum(a["peak"] <= 3 for a in samples),
                    "fallback": sum(s["whole"] for r in valid for s in r["steps"])
                    if m == "final"
                    else 0,
                    "pre": sum(
                        bool(s["moved"]) for r in valid for s in r["steps"][:400]
                    )
                    if m == "final"
                    else 0,
                    "later": sum(
                        bool(s["moved"]) for r in valid for s in r["steps"][400:]
                    )
                    if m == "final"
                    else 0,
                    **{
                        k: sum(f[j] for f in flags)
                        for j, k in enumerate(("primary", "quality", "closed"))
                    },
                }
            )
        for k, scale in (
            ("gap", 1000),
            ("peak", 1000),
            ("depth", 1000),
            ("strain", 1000000),
        ):
            x = [r["base"][k] for r in valid]
            y = [r["final"][k] for r in valid]
            diff = np.array(y) - np.array(x)
            changes.append(
                {
                    "group": group,
                    "metric": k,
                    "scale": scale,
                    "n": len(x),
                    "before": round(sum(x) * scale),
                    "after": round(sum(y) * scale),
                    "median_delta": round(float(np.median(diff)) * scale) if x else 0,
                    "decrease": int((diff < 0).sum()),
                    "increase": int((diff > 0).sum()),
                }
            )
    return {"gravity_zones.csv": total, "gravity_changes.csv": changes}


def run(val, adr, refs, root, first, published):
    meta, cfg, pair = g.prepare(val, adr, refs, root)
    audit(root, True)
    src = root / "generated_zones"
    if (
        digest(src / "all/done.json") != PARENT
        or cfg.frame_cap != 240
        or cfg.stop_at_static
    ):
        raise ValueError("Changed inputs")
    prior = read(src / "results.json")
    locations = {v["rank"]: (j, v["previous"]) for j, v in enumerate(g.archived(root))}
    archive = {r["rank"]: r for r in read(root / "assembly_crossings/results.json")}
    out = root / "gravity_zones"
    out.mkdir(exist_ok=True)
    protocol = {
        "study": meta,
        "parent": PARENT,
        "spec": digest(PLAN),
        "code": digest(Path(__file__)),
        "helpers": g.signature(
            (
                "audit_assembly_openings",
                "audit_assembly_height",
                "discordant_assembly",
                "diagnose_assembly_stages",
            )
        ),
    }
    if first:
        record_json(out / "protocol.json", protocol)
    else:
        old = read(out / ("all" if published else "first") / "done.json")
        if (
            protocol != read(out / "protocol.json")
            or digest(out / "protocol.json") != old["source"]
            or any(digest(out / k) != v for k, v in old["files"].items())
        ):
            raise ValueError("Checkpoint mismatch")
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    body = z.procedural_body()
    for j, r in enumerate(prior[:1] if first else prior):
        i = r["rank"]
        pos, prev = locations[i]
        objs = pair(i)
        row = {"rank": i, "winner": r["winner"]}
        for arm in g.ARMS:
            path = g.location(root, pos, prev, arm) / "pattern.npz"
            dest = out / f"run_{j}_{arm}.npz"
            if published and not dest.with_suffix(".json").exists():
                raise ValueError("Missing replay")
            row[arm] = trial(
                objs[arm],
                body,
                cfg,
                path,
                r[arm],
                archive[i][arm]["sha256"],
                dest,
                stamp,
            )
            files[dest.with_suffix(".json").name] = digest(dest.with_suffix(".json"))
            if "archive" in row[arm]:
                files[dest.name] = row[arm]["archive"]
            print("checked", j + 1, arm, flush=True)
        rows.append(row)
    data = {} if first else tables(rows)
    part = "first" if first else "all"
    if not published:
        g.finish(out, part, files, data)
    for name, t in data.items():
        if (out / part / name).read_bytes() != g.render(t) or (
            published and Path("reports", name).read_bytes() != g.render(t)
        ):
            raise ValueError("Table drift")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    for flag in ("first", "published"):
        mode.add_argument("--" + flag, action="store_true")
    run(**vars(p.parse_args()))

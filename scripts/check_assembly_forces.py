"""Compare sewing and body contact during the first forty gravity-free frames."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
from audit_assembly_openings import archived, location
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from diagnose_assembly_stages import intersections
from direct_gather_mode import finish
from discordant_assembly import prepare
from paired8_transfer import load_sources, reference
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.pipeline import xpbd
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata

SPEC = Path("docs/assembly-forces.md")
ARCH = "b0a784cc889d97bba53a3d532727b1b8883a931d51c56dccf93296021e1c590a"
ARMS = ("both", "sew", "body", "neither")


def disable(group):
    if not len(group.sew_idx):
        raise ValueError("Empty original group")
    return replace(group, sew_idx=group.sew_idx[:0])


def generate(mesh, body, cfg, arm, path):
    keep = []

    def record(f, x, info):
        if f != len(keep) or not np.isfinite(x).all():
            raise ValueError("Invalid frame")
        keep.append(x.copy())
        return False

    ctrl = body if arm in ("both", "body") else None
    if arm in ("body", "neither"):
        build = xpbd.build_constraints
        # Override only in this serial CPU call. Contact and measurement
        # topology are computed before removing the distance projections.
        with patch.object(
            xpbd,
            "build_constraints",
            side_effect=lambda *a, **kw: disable(build(*a, **kw)),
        ) as override:
            res = xpbd.simulate(mesh, ctrl, cfg, callback=record)
            override.assert_called_once()
    else:
        res = xpbd.simulate(mesh, ctrl, cfg, callback=record)
    if res.meta["stopped_by"] != "frame_cap" or len(keep) != 40:
        raise ValueError("Stopped early")
    np.testing.assert_array_equal(
        res.positions,
        np.asarray(keep)[res.frames, :].astype(np.asarray(res.positions).dtype),
    )
    with path.open("xb") as fd:
        np.savez_compressed(fd, history=np.asarray(keep))
    record_json(
        path.with_suffix(".json"), {"sha256": digest(path), "arm": arm, "frames": 40}
    )


def replay(mesh, cfg, orig, arm, path):
    if read(path.with_suffix(".json")) != {
        "sha256": digest(path),
        "arm": arm,
        "frames": 40,
    }:
        raise ValueError("Invalid control receipt")
    node = xpbd.build_constraints(mesh, cfg).node
    with np.load(path, allow_pickle=False) as data:
        hist = data["history"]
    if hist.shape != (40, *mesh.x.shape) or not np.isfinite(hist).all():
        raise ValueError("Incomplete control")
    if arm == "both":
        np.testing.assert_array_equal(hist[::10].astype(orig.dtype), orig)
    rows = []
    for f, x in enumerate(hist):
        _, n, same = intersections(x, mesh, node)
        mean = float(np.mean(xpbd.seam_alignment(x, mesh)[0]))
        rows.append(
            {
                "frame": f,
                "remote": n,
                "same": same,
                "across": n - same,
                "gap_um": round(1000 * mean),
            }
        )
    return rows


def metrics(states):
    z = [s["frame"] for s in states if s["remote"]]
    return {
        "any": int(bool(z)),
        "first": min(z) if z else None,
        "within": int(any(v["same"] for v in states)),
        "across": int(any(v["across"] for v in states)),
        "affected": len(z),
        "gap": states[-1]["gap_um"] / 1000,
    }


def decision(patterns):
    return {
        "internal": int(sum(n for v, n in patterns.items() if v[3]) >= 4),
        "sewing": int(sum(n for v, n in patterns.items() if v[1:] == (1, 0, 0)) >= 4),
        "body": int(sum(n for v, n in patterns.items() if v[1:] == (0, 1, 0)) >= 4),
        "interaction": int(patterns[(1, 0, 0, 0)] >= 4),
    }


def tables(rows):
    summary = []
    combos = []
    for clean, n in ((True, 6), (False, 1)):
        sub = [[metrics(v[a]) for a in ARMS] for v in rows if v["clear"] == clean]
        if len(sub) != n:
            raise ValueError("Selection changed")
        for j, a in enumerate(ARMS):
            vs = [r[j] for r in sub]
            first = [v["first"] for v in vs if v["first"] is not None]
            summary.append(
                {
                    "clear": int(clean),
                    "n": n,
                    "arm": a,
                    **{k: sum(v[k] for v in vs) for k in ("any", "within", "across")},
                    "median_first_if_hit": median(first) if first else "",
                    "median_frames": median(v["affected"] for v in vs),
                    "median_last_gap_mm": round(median(v["gap"] for v in vs), 4),
                }
            )
        patterns = Counter(tuple(v["any"] for v in r) for r in sub)
        for z, freq in sorted(patterns.items()):
            combos.append(
                {"clear": int(clean), **dict(zip(ARMS, z, strict=True)), "n": freq}
            )
        if clean:
            gate = decision(patterns)
    return {
        "sewforce_counts.csv": summary,
        "sewforce_outcomes.csv": combos,
        "sewforce_gate.csv": [gate],
    }


def run(val, adr, refs, root, first, published):
    meta, cfg, _ = prepare(val, adr, refs, root)
    data = archived(root)
    parent = root / "assembly_crossings"
    prev, idx = inputs(parent, "all", "audit_assembly_crossings")
    if (
        digest(parent / "all/done.json") != ARCH
        or prev["study"] != meta
        or any(digest(parent / k) != h for k, h in idx.items())
    ):
        raise ValueError("Parent drift")
    prior = read(parent / "results.json")
    cfg = replace(cfg, frame_cap=40)
    if (
        cfg.closed_seams
        or cfg.stop_at_static
        or cfg.device != "cpu"
        or not cfg.self_collision
        or cfg.backend != "warp"
        or any(xpbd.gravity_scale_at(f, cfg) != 0 for f in range(40))
    ):
        raise ValueError("Invalid settings")
    truth = load_sources(val, adr, refs)[-1]
    body = procedural_body()
    out = root / "assembly_forces"
    out.mkdir(exist_ok=True)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "study": meta,
        "input": ARCH,
        "arms": list(ARMS),
        "frames": 40,
        "helpers": {
            **prev["helpers"],
            **signature(
                (
                    "audit_assembly_crossings",
                    "discordant_assembly",
                    "diagnose_assembly_stages",
                )
            ),
        },
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        before, files = inputs(
            out, "all" if published else "first", Path(__file__).stem
        )
        if before != stamp or any(digest(out / k) != h for k, h in files.items()):
            raise ValueError("Prior trials changed")
    rows = []
    files = {}
    for j, d in enumerate(data[:1] if first else data):
        i = d["rank"]
        p = reference(truth[i - 1])[0]
        mesh = mesh_pattern(p, 25, use_triangle=True)
        mesh.x = place_metadata(mesh, p)
        initial = mesh.x.copy()
        path = location(root, j, d["previous"], "source") / "pattern.npz"
        if prior[j]["rank"] != i or digest(path) != prior[j]["source"]["sha256"]:
            raise ValueError("Wrong trajectory")
        with np.load(path, allow_pickle=False) as z:
            for k, v in (
                ("start", mesh.x),
                ("faces", mesh.faces),
                ("rest", mesh.rest_2d),
                ("vertex_panel", mesh.vertex_panel),
            ):
                np.testing.assert_array_equal(z[k], v)
            np.testing.assert_array_equal(z["frames"][:4], [0, 10, 20, 30])
            orig = z["history"][:4]
        row = {"rank": i, "clear": prior[j]["source"]["stage"] != "initial"}
        for a in ARMS:
            target = out / f"{j:02d}_{a}.npz"
            if not target.exists():
                if published or (not first and j == 0):
                    raise ValueError("Missing saved simulation")
                generate(mesh, body, cfg, a, target)
            np.testing.assert_array_equal(initial, mesh.x)
            row[a] = replay(mesh, cfg, orig, a, target)
            for f in (target, target.with_suffix(".json")):
                files[f.name] = digest(f)
            print("Checked", j + 1, a, flush=True)
        rows.append(row)
    name = "pilot.json" if first else "results.json"
    if not first and rows[:1] != read(out / "pilot.json"):
        raise ValueError("Pilot changed")
    extra = {} if first else tables(rows)
    part = "first" if first else "all"
    if published:
        if read(out / name) != rows:
            raise ValueError("Mismatch in replay")
    else:
        record_json(out / name, rows)
        files[name] = digest(out / name)
        finish(out, part, files, extra)
    for k, t in extra.items():
        p = out / part / k
        if p.read_bytes() != render(t) or (
            published and Path("reports", k).read_bytes() != render(t)
        ):
            raise ValueError("Report mismatch")
        print(k, digest(p))
    print(digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))

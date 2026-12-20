"""Remove inherited velocity while applying the original sewing projections."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import median

import numpy as np
from check_assembly_forces import generate, metrics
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

SPEC = Path("docs/assembly-reset.md")
FORCE = "af33f65ae45ae08f81d12e120946adba5250bb47c65bf7997f6e5161994b7bd8"
ARMS = ("both", "sew")


def milestone(seq, start, div):
    hit = False
    for v in seq:
        hit |= bool(v["remote"])
        if v["gap_um"] * div <= start:
            return v["frame"], not hit
    return None, False


def summary(rows, baseline):
    scores = []
    milestones = []
    for clean, n in ((True, 6), (False, 1)):
        sel = [
            (r, b) for r, b in zip(rows, baseline, strict=True) if r["clear"] == clean
        ]
        if len(sel) != n:
            raise ValueError("Population change")
        for arm in ARMS:
            g = [(metrics(r[arm]), metrics(b[arm])) for r, b in sel]
            close = [x["gap"] <= y["gap"] + 1 for x, y in g]
            scores.append(
                {
                    "clear": int(clean),
                    "method": arm,
                    "n": n,
                    "original_hit": sum(y["any"] for x, y in g),
                    "reset_hit": sum(x["any"] for x, y in g),
                    "frames_base": median(y["affected"] for x, y in g),
                    "frames_reset": median(x["affected"] for x, y in g),
                    "gap_base": round(median(y["gap"] for x, y in g), 4),
                    "gap_reset": round(median(x["gap"] for x, y in g), 4),
                    "closed": sum(close),
                    "closed_half": sum(
                        c and x["affected"] * 2 <= y["affected"]
                        for c, (x, y) in zip(close, g, strict=True)
                    ),
                    "closed_clear": sum(
                        c and not x["any"] for c, (x, y) in zip(close, g, strict=True)
                    ),
                }
            )
            for d in (2, 10):
                z = [
                    (
                        milestone(r[arm], r["start_um"], d),
                        milestone(b[arm], r["start_um"], d),
                    )
                    for r, b in sel
                ]
                entry = {"clear": int(clean), "method": arm, "n": n, "divisor": d}
                for mode, idx in (("base", 1), ("reset", 0)):
                    frames = [p[idx][0] for p in z if p[idx][0] is not None]
                    entry.update(
                        {
                            mode + "_reached": len(frames),
                            mode + "_first": median(frames) if frames else "",
                            mode + "_clear": sum(p[idx][1] for p in z),
                        }
                    )
                entry.update(
                    gain=sum(a[1] and not b[1] for a, b in z),
                    loss=sum(b[1] and not a[1] for a, b in z),
                )
                milestones.append(entry)
    a, b = scores[:2]
    gate = {
        "advance": int(a["closed_clear"] >= 4),
        "inspect": int(a["closed_half"] >= 4),
        "free_conflicts": int(b["reset_hit"] >= 4),
    }
    return {
        "sewreset_counts.csv": scores,
        "sewreset_milestones.csv": milestones,
        "sewreset_gate.csv": [gate],
    }


def evaluate(path, mesh, cfg, arm):
    receipt = read(path.with_suffix(".json"))
    if receipt != {"sha256": digest(path), "arm": arm, "frames": 40}:
        raise ValueError("Changed positions")
    with np.load(path, allow_pickle=False) as fd:
        hist = fd["history"]
    if hist.shape != (40, *mesh.x.shape) or not np.isfinite(hist).all():
        raise ValueError("Invalid trajectory")
    node = xpbd.build_constraints(mesh, cfg).node
    states = []
    for f, x in enumerate(hist):
        _, n, s = intersections(x, mesh, node)
        states.append(
            {
                "frame": f,
                "remote": n,
                "same": s,
                "across": n - s,
                "gap_um": round(1000 * float(np.mean(xpbd.seam_alignment(x, mesh)[0]))),
            }
        )
    return states


def reset_damping(h):
    # A rounded reciprocal can leave a nonzero velocity multiplier.
    v = 1 / h
    return float(np.nextafter(v, np.inf)) if v * h < 1 else v


def run(val, adr, refs, root, first, published):
    parent = root / "assembly_forces"
    stamp, idx = inputs(parent, "all", "check_assembly_forces")
    meta, cfg, _ = prepare(val, adr, refs, root)
    if (
        digest(parent / "all/done.json") != FORCE
        or stamp["study"] != meta
        or any(digest(parent / k) != v for k, v in idx.items())
    ):
        raise ValueError("Different force control")
    cfg = replace(cfg, damping=reset_damping(cfg.h), frame_cap=40)
    if (
        max(0.0, 1.0 - cfg.damping * cfg.h) != 0
        or cfg.fps != 60
        or cfg.substeps != 10
        or cfg.backend != "warp"
        or cfg.device != "cpu"
        or not cfg.self_collision
        or cfg.sew_max_step_mm != 3
        or cfg.sew_ramp_frames != 40
        or any(xpbd.gravity_scale_at(f, cfg) != 0 for f in range(40))
    ):
        raise ValueError("Unexpected settings")
    baseline = read(parent / "results.json")
    truth = load_sources(val, adr, refs)[-1]
    body = procedural_body()
    out = root / "assembly_reset"
    out.mkdir(exist_ok=True)
    protocol = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "input": FORCE,
        "damping": cfg.damping,
        "frames": 40,
        "helpers": {**stamp["helpers"], **signature(("check_assembly_forces",))},
    }
    if first:
        record_json(out / "protocol.json", protocol)
    else:
        prev, saved = inputs(out, "all" if published else "first", Path(__file__).stem)
        if prev != protocol or any(digest(out / k) != v for k, v in saved.items()):
            raise ValueError("Trial changed")
    files = {}
    rows = []
    for j, b in enumerate(baseline[:1] if first else baseline):
        i = b["rank"]
        obj = reference(truth[i - 1])[0]
        mesh = mesh_pattern(obj, 25, use_triangle=True)
        mesh.x = place_metadata(mesh, obj)
        initial = mesh.x.copy()
        row = {
            "rank": i,
            "clear": b["clear"],
            "start_um": round(
                1000 * float(np.mean(xpbd.seam_alignment(mesh.x, mesh)[0]))
            ),
        }
        for arm in ARMS:
            name = f"{j:02d}_{arm}.npz"
            path = out / name
            if evaluate(parent / name, mesh, cfg, arm) != b[arm]:
                raise ValueError("Different parent score")
            if not path.exists():
                if published or (not first and not j):
                    raise ValueError("Missing saved trial")
                generate(mesh, body, cfg, arm, path)
            np.testing.assert_array_equal(initial, mesh.x)
            row[arm] = evaluate(path, mesh, cfg, arm)
            for k in (path, path.with_suffix(".json")):
                files[k.name] = digest(k)
            print("Checked", j + 1, arm, flush=True)
        rows.append(row)
    name = "pilot.json" if first else "results.json"
    if not first and rows[:1] != read(out / "pilot.json"):
        raise ValueError("Pilot changed")
    extra = {} if first else summary(rows, baseline)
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

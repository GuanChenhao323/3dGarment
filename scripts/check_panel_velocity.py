"""Project carried velocities separately on each sewn source panel in a CPU replay."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from check_assembly_forces import generate
from check_assembly_reset import ARMS, FORCE, evaluate, summary
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from discordant_assembly import prepare
from paired8_transfer import load_sources, reference
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.pipeline import xpbd, xpbd_warp
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata

SPEC = Path("docs/assembly-rigid.md")
RESET = "5be32000ef72d6863ce6cd82780e38da83919c55071f46ea0f6d11c2adec70eb"
MODES = ("rigid", "translate")
PROBES = {"identity": "assembly_forces", "zero": "assembly_reset"}


def partition(labels, mass):
    labels = np.asarray(labels)
    mass = np.asarray(mass, dtype=float)
    if (
        labels.ndim != 1
        or labels.shape != mass.shape
        or not np.isfinite(mass).all()
        or (mass <= 0).any()
    ):
        raise ValueError("Invalid masses")
    result = []
    for p in np.unique(labels):
        g = np.flatnonzero(labels == p)
        result.append((g, mass[g] / mass[g].sum()))
    if sum(len(g) for g, w in result) != len(labels) or not result:
        raise ValueError("Incomplete panel partition")
    return result


def project(x, v, parts, mode):
    if mode == "zero":
        return np.zeros_like(v)
    if mode == "identity":
        return v.copy()
    if mode not in MODES:
        raise ValueError("Unknown filter")
    z = np.empty_like(v, dtype=float)
    for g, w in parts:
        vel = v[g].astype(float)
        u = w @ vel
        if mode == "translate":
            z[g] = u
            continue
        a = x[g].astype(float)
        r = a - w @ a
        cov = (r.T * w) @ r
        inertia = np.eye(3) * np.trace(cov) - cov
        if np.linalg.eigvalsh(inertia)[0] <= 1e-12 * np.trace(inertia):
            raise ValueError("Singular panel inertia")
        spin = np.linalg.solve(inertia, w @ np.cross(r, vel - u))
        z[g] = u + np.cross(spin, r)
    if not np.isfinite(z).all():
        raise ValueError("Divergent velocity")
    return z.astype(v.dtype)


def trial(mesh, body, cfg, arm, mode, path):
    cs = xpbd.build_constraints(mesh, cfg)
    parts = partition(mesh.vertex_panel, cs.mass)
    if (
        len(parts) != len(mesh.panel_names)
        or (cs.inv_mass <= 0).any()
        or not np.allclose(cs.mass * cs.inv_mass, 1)
        or cfg.device != "cpu"
    ):
        raise ValueError("Unexpected pins, panels or device")
    calls = 0
    wp = xpbd_warp.wp
    original = wp.launch

    def intercept(kernel, *args, **kwargs):
        nonlocal calls
        result = original(kernel, *args, **kwargs)
        if kernel is xpbd_warp.k_update_velocity:
            n, inputs = args
            x, _, _, inv, v, h = inputs
            if n != len(cs.mass) or cfg.h != h or not v.device.is_cpu:
                raise ValueError("Changed update")
            if calls == 0:
                np.testing.assert_array_equal(
                    inv.numpy(), cs.inv_mass.astype(np.float32)
                )
            v.assign(project(x.numpy(), v.numpy(), parts, mode))
            calls += 1
        return result

    # Only this synchronous CPU trial runs in the process. Do not modify solver files.
    with patch.object(wp, "launch", intercept):
        generate(mesh, body, cfg, arm, path)
    if calls != 400 or wp.launch is not original:
        raise ValueError("Unexpected update count")
    record_json(
        path.with_suffix(".calls.json"),
        {"calls": calls, "mode": mode, "sha256": digest(path)},
    )


def report(rows, baseline):
    result = {}
    for mode in ("reset", *MODES):
        cohort = [
            {"clear": r["clear"], "start_um": r["start_um"], **r[mode]} for r in rows
        ]
        for key, records in summary(cohort, baseline).items():
            dst = result.setdefault(key.replace("sewreset", "panelvel"), [])
            for entry in records:
                dst.append(
                    {
                        "filter": mode,
                        **{
                            k.replace("reset", "filtered"): v
                            for k, v in entry.items()
                            if k != "free_conflicts"
                        },
                    }
                )
    return result


def run(val, adr, refs, root, first, published):
    meta, cfg, _ = prepare(val, adr, refs, root)
    parents = []
    helpers = {}
    for name, code, sha in (
        ("assembly_forces", "check_assembly_forces", FORCE),
        ("assembly_reset", "check_assembly_reset", RESET),
    ):
        parent = root / name
        stamp, idx = inputs(parent, "all", code)
        if (
            digest(parent / "all/done.json") != sha
            or any(digest(parent / k) != v for k, v in idx.items())
            or (name == "assembly_forces" and stamp["study"] != meta)
        ):
            raise ValueError("Stale controls")
        parents.append(read(parent / "results.json"))
        helpers.update(stamp["helpers"])
    baseline, reset = parents
    cfg = replace(cfg, frame_cap=40)
    if (
        cfg.device != "cpu"
        or cfg.backend != "warp"
        or cfg.stop_at_static
        or cfg.substeps != 10
        or any(xpbd.gravity_scale_at(f, cfg) != 0 for f in range(40))
    ):
        raise ValueError("Changed schedule")
    truth = load_sources(val, adr, refs)[-1]
    body = procedural_body()
    out = root / "panel_velocity"
    out.mkdir(exist_ok=True)
    protocol = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": [FORCE, RESET],
        "helpers": {
            **helpers,
            **signature(("check_assembly_reset", "check_assembly_forces")),
        },
    }
    if first:
        record_json(out / "protocol.json", protocol)
    else:
        prev, saved = inputs(out, "all" if published else "first", Path(__file__).stem)
        if prev != protocol or any(digest(out / k) != v for k, v in saved.items()):
            raise ValueError("Trial changed")
    rows = []
    files = {}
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
        if any(reset[j][k] != v for k, v in row.items()):
            raise ValueError("Unpaired trial")
        for arm in ARMS:
            name = f"{j:02d}_{arm}.npz"
            for pr, old in zip(PROBES.values(), parents, strict=True):
                if evaluate(root / pr / name, mesh, cfg, arm) != old[j][arm]:
                    raise ValueError("Different parent score")
            row.setdefault("reset", {})[arm] = reset[j][arm]
            for mode in (*PROBES, *MODES) if j == 0 else MODES:
                path = out / (mode + "_" + name)
                if not path.exists():
                    if published or (not first and j == 0):
                        raise ValueError("Missing saved trial")
                    trial(mesh, body, cfg, arm, mode, path)
                np.testing.assert_array_equal(initial, mesh.x)
                receipt = path.with_suffix(".calls.json")
                if read(receipt) != {
                    "calls": 400,
                    "mode": mode,
                    "sha256": digest(path),
                }:
                    raise ValueError("Interception count")
                if mode in PROBES:
                    with (
                        np.load(path, allow_pickle=False) as a,
                        np.load(root / PROBES[mode] / name, allow_pickle=False) as t,
                    ):
                        np.testing.assert_array_equal(a["history"], t["history"])
                else:
                    row.setdefault(mode, {})[arm] = evaluate(path, mesh, cfg, arm)
                for k in (path, path.with_suffix(".json"), receipt):
                    files[k.name] = digest(k)
                print("Checked", j + 1, arm, mode, flush=True)
        rows.append(row)
    name = "pilot.json" if first else "results.json"
    if not first and rows[:1] != read(out / "pilot.json"):
        raise ValueError("Pilot changed")
    extra = {} if first else report(rows, baseline)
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

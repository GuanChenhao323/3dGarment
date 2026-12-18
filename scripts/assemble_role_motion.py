"""Trace one predetermined generated pattern across a digital change and a gather edit."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_gain_assembly import measure
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from trace_generated_assembly import assemble
from transfer_role_motion import index, reconstruct

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.xpbd import XPBDConfig, seam_alignment

ARMS = (("original", "base"), ("direct", "base"), ("direct", "edit"))
FIELDS = (
    "vertices",
    "faces",
    "frames",
    "start_remote",
    "f40_remote",
    "f239_remote",
    "inside",
    "drop_um",
    "strain95_ppm",
    "seam_mean_um",
    "seam_max_um",
    "converged",
)


def select(rows):
    ids = [r["rank"] for r in rows if r["distinct"]]
    return min(ids, default=None), len(ids)


def verify(folder, p, body, cfg):
    a = read(folder / "audit.json")
    path = folder / "pattern.npz"
    if (
        not a.get("xpbd")
        or a["xpbd"]["stopped_by"] != "frame_cap"
        or a["xpbd"]["frames_simulated"] != 240
    ):
        return dict.fromkeys(FIELDS, -1)
    v = measure(folder, p, body, cfg)
    mesh = mesh_pattern(p, 25, use_triangle=True)
    with np.load(path, allow_pickle=False) as f:
        points = f["final"]
        if not np.isfinite(points).all():
            raise ValueError("Nonfinite points")
        mean, peak = seam_alignment(points, mesh)
        e = mesh.edges()

        def length(x):
            return np.linalg.norm(x[e[:, 1]] - x[e[:, 0]], axis=1)

        strain = np.abs(length(points) / np.maximum(length(mesh.rest_2d), 1e-9) - 1)
        if (
            v["seam_mean_um"] != round(1000 * float(np.mean(mean)))
            or v["seam_max_um"] != round(1000 * float(np.max(peak)))
            or v["strain95_ppm"] != round(1e6 * float(np.percentile(strain, 95)))
        ):
            raise ValueError("Final measurements differ")
    return {k: v[k] for k in FIELDS}


def run(root, first, published):
    src, m, ids = index(root)
    loc = root / "motion_transfer"
    old, idx = inputs(loc, "all", "transfer_role_motion")
    if old != m:
        raise ValueError("Stale transfer")
    rows = [checked(loc, idx, i) for i in ids]
    chosen, n = select(rows)
    out = root / "motion_assembly"
    cfg = XPBDConfig.from_yaml(
        "configs/xpbd_default.yaml",
        backend="warp",
        device="cpu",
        frame_cap=240,
        stop_at_static=False,
        time_cap_s=300.0,
    )
    body = procedural_body()
    meta = json.loads(
        compact(
            {
                "code": digest(Path(__file__)),
                "code_name": Path(__file__).name,
                "parent": digest(loc / "all/done.json"),
                "eligible": n,
                "rank": chosen,
                "config": cfg.to_dict(),
                "spacing": 25,
                "helpers": {
                    **m["helpers"],
                    **signature(
                        (
                            "transfer_role_motion",
                            "check_gain_assembly",
                            "diagnose_assembly_stages",
                            "trace_generated_assembly",
                            "direct_gather_mode",
                        )
                    ),
                },
                "modules": {
                    **m["modules"],
                    **{
                        k: digest(Path("sewable") / (k + ".py"))
                        for k in (
                            "pipeline/xpbd",
                            "pipeline/xpbd_warp",
                            "pipeline/place",
                            "pipeline/body",
                        )
                    },
                },
            }
        )
    )
    if published:
        if inputs(out, "all", Path(__file__).stem)[0] != meta:
            raise ValueError("Changed simulation")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
    source = digest(out / "protocol.json")
    files = {}
    summary = []
    if chosen is not None:
        cases, z = reconstruct(root, src, chosen)
        anchor = next(r for r in rows if r["rank"] == chosen)
        if not z["distinct"] or any(
            anchor[k] != json.loads(compact(v)) for k, v in z.items()
        ):
            raise ValueError("Selection mismatch")
        for s, k in ARMS[:1] if first else ARMS:
            arm = s + "_" + k
            p, _ops, _truth, facts = cases[s, k]
            if anchor["proof"][arm]["analytic"] != facts:
                raise ValueError("Lost input")
            folder = out / arm
            path = folder / "pattern.npz"
            log = folder / "audit.json"
            if not published and not log.exists():
                folder.mkdir(exist_ok=True)
                if path.exists():
                    raise ValueError("Unregistered prior trajectory")
                info = {"source": source, "arm": arm}
                try:
                    info["xpbd"] = assemble(p, body, cfg, 25, path)
                except (
                    ValueError,
                    RuntimeError,
                    ArithmeticError,
                    AssertionError,
                ) as exc:
                    info["failure"] = [type(exc).__name__, str(exc)[:250]]
                record_json(log, json.loads(compact(info)))
            saved = read(log)
            if saved["source"] != source or saved["arm"] != arm:
                raise ValueError("Changed simulation parent")
            files[arm + "/audit.json"] = digest(log)
            if path.is_file():
                files[arm + "/pattern.npz"] = digest(path)
                if saved.get("xpbd") and saved["xpbd"]["sha256"] != digest(path):
                    raise ValueError("Changed trajectory")
            elif saved.get("xpbd"):
                raise ValueError("Missing trajectory")
            result = verify(folder, p, body, cfg)
            sim = saved.get("xpbd", {})
            summary.append(
                dict(
                    arm=arm,
                    eligible=n,
                    attempted=1,
                    completed=int(result["frames"] == 240),
                    exception=int("failure" in saved),
                    simulated=sim.get("frames_simulated", 0),
                    reference_over=len(facts["bad"]),
                    own_over=len(facts["own_bad"]),
                    **result,
                )
            )
            print(arm, summary[-1]["completed"], flush=True)
    else:
        summary = [{"arm": "none", "eligible": 0, "attempted": 0, "completed": 0}]
    reports = {} if first else {"assembly_motion.csv": summary}
    part = "first" if first else "all"
    if not first:
        pilot = inputs(out, "first", Path(__file__).stem)[1]
        if any(files[k] != v for k, v in pilot.items()):
            raise ValueError("Changed pilot")
    if published:
        locked = inputs(out, "all", Path(__file__).stem)[1]
        if files != {k: v for k, v in locked.items() if not k.endswith(".csv")}:
            raise ValueError("Different simulation files")
    else:
        finish(out, part, files, reports)
    for k, v in reports.items():
        if (
            published
            and not render(v)
            == (out / part / k).read_bytes()
            == (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Different report")
        print(k, digest(out / part / k), render(v).decode())
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

"""Replay temporary opening support, followed by 180 frames of free motion."""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
from audit_assembly_openings import archived, highest, inspect, location
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from discordant_assembly import ARMS, prepare, trial
from paired8_transfer import load_sources, reference
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import build_constraints
from sewable.pipeline.xpbd_warp import simulate_warp

PLAN = Path("docs/released-waist.md")
BASE = "10f413626d2c13500e9427eb35e8c9ca26007c74b974d63059ccf6fc637766af"


class TemporaryWaist:
    def __init__(self, ids, waist_mm, substeps):
        self.ids = np.unique(ids)
        self.target = waist_mm / 1000
        self.steps = substeps
        self.calls = 0
        self.active = 0

    def initialize(self, cs, x):
        self.y = x[self.ids, 1].copy()
        return x

    def accept(self, x):
        self.calls += 1
        if self.calls <= 60 * self.steps:
            self.active += 1
            fraction = min(1, self.calls / (10 * self.steps))
            bound = (1 - fraction) * self.y + fraction * self.target
            x[self.ids, 1] = np.maximum(x[self.ids, 1], bound)
            if (x[self.ids, 1] + 1e-6 < bound).any():
                raise ArithmeticError("Attachment failure")
        return x


def simulate(path, p, body, cfg):
    mesh = mesh_pattern(p, 25, use_triangle=True)
    mesh.x = place_metadata(mesh, p)
    groups, _, _ = highest(mesh, build_constraints(mesh, cfg).node, mesh.x)
    if not groups:
        raise ValueError("Undetermined opening")
    op = TemporaryWaist(np.concatenate(groups), body.landmarks["waist_y"], cfg.substeps)
    result = simulate_warp(mesh, body, cfg, step_filter=op)
    if (
        op.calls != 240 * cfg.substeps
        or op.active != 60 * cfg.substeps
        or not np.isfinite(result.final).all()
    ):
        raise ArithmeticError("Incomplete run")
    for f, a in zip(result.frames, result.positions):
        if 10 <= f < 60 and a[op.ids, 1].min() < op.target * 1000 - 1e-3:
            raise ArithmeticError("Recorded attachment failure")
    np.savez_compressed(
        path,
        rest=mesh.rest_2d,
        faces=mesh.faces,
        start=mesh.x,
        final=result.final,
        vertex_panel=mesh.vertex_panel,
        history=np.array(result.positions),
        frames=np.array(result.frames),
    )
    edges = mesh.edges()

    def lengths(x):
        return np.linalg.norm(x[edges[:, 1]] - x[edges[:, 0]], axis=1)

    strain = np.abs(lengths(result.final) / np.maximum(lengths(mesh.rest_2d), 1e-9) - 1)
    return {
        **result.summary(),
        "vertices": mesh.n_vertices,
        "faces": len(mesh.faces),
        "p95_abs_strain": float(np.percentile(strain, 95)),
        "stopped_by": result.meta["stopped_by"],
        "converged": result.converged,
        "sha256": digest(path),
        "active": op.active,
        "released": op.calls - op.active,
        "attached": len(op.ids),
    }


def retained(state, hip):
    return bool(state and state["turns"] and state["height"] >= hip)


def tables(rows, arms, hip):
    summary = []
    for arm in arms:
        g = [r for r in rows if r["arm"] == arm]
        for frame in ("40", "60", "239"):
            for treatment in ("original", "released"):
                done = [r[treatment] for r in g if r[treatment]]
                measures = [r["state"] for r in done]
                samples = [r["opening"]["states"][frame] for r in done]

                def med(seq):
                    values = list(seq)
                    return round(median(values), 2) if values else ""

                summary.append(
                    {
                        "arm": arm,
                        "frame": frame,
                        "condition": treatment,
                        "n": len(g),
                        "completed": len(done),
                        "retained": sum(retained(s, hip) for s in samples),
                        "whole_loss": sum(s["below"] for s in samples),
                        "median_height_mm": med(s["height"] for s in samples),
                        "clear": sum(z["f" + frame + "_remote"] == 0 for z in measures),
                        "median_remote": med(
                            z["f" + frame + "_remote"] for z in measures
                        ),
                        "final_converged": sum(z["converged"] for z in measures),
                        "final_no_inside": sum(z["inside"] == 0 for z in measures),
                        "final_median_strain95_pct": med(
                            z["strain95_ppm"] / 1e4 for z in measures
                        ),
                        "final_all_checks": sum(
                            retained(s, hip)
                            and z["converged"]
                            and not z["inside"]
                            and not z["f239_remote"]
                            for z, s in zip(measures, samples)
                        )
                        if frame == "239"
                        else "",
                    }
                )
    return {"released_waist" + ("_generated" if arms == ARMS else "") + ".csv": summary}


def proceed(table):
    before, after = [r for r in table if r["frame"] == "239"]
    return (
        after["retained"] >= before["retained"] + 2
        and after["whole_loss"] <= before["whole_loss"]
        and after["completed"] == before["n"]
    )


def verify(path, script, part="all"):
    _, idx = inputs(path, part, script)
    if any(digest(path / k) != v for k, v in idx.items()):
        raise ValueError("Study drift")
    return digest(path / part / "done.json")


def run(val, adr, refs, root, first, published, generated):
    meta, cfg, pair = prepare(val, adr, refs, root)
    source = archived(root)
    baseline = root / "assembly_openings"
    if verify(baseline, "audit_assembly_openings") != BASE:
        raise ValueError("Baseline drift")
    data = read(baseline / "results.json")
    predictions = read(root / "discordant_assembly/outcomes.json")
    truth = load_sources(val, adr, refs)[-1]
    body = procedural_body()
    hip = body.landmarks["hip_y"]
    parent = root / "released_waist"
    arms = ARMS if generated else ("source",)
    out = root / "released_waist_generated" if generated else parent
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "study": meta,
        "plan": digest(PLAN),
        "base": BASE,
        "arms": list(arms),
        "helpers": signature(
            (
                "audit_assembly_openings",
                "discordant_assembly",
                "check_gain_assembly",
                "paired8_transfer",
            )
        ),
    }
    if generated:
        stamp["source"] = verify(parent, Path(__file__).stem)
        if not proceed(
            tables(read(parent / "results.json"), ("source",), hip)[
                "released_waist.csv"
            ]
        ):
            raise ValueError("Stop at source controls")
    out.mkdir(exist_ok=True)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        verify(out, Path(__file__).stem, "all" if published else "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    files = {}
    rows = []
    for j, v in enumerate(data[:1] if first else data):
        i = v["rank"]
        if source[j]["rank"] != i or predictions[j]["rank"] != i:
            raise ValueError("Pair drift")
        objs = pair(i) if generated else {"source": reference(truth[i - 1])[0]}
        for arm in arms:
            p = objs[arm]
            orig = location(root, j, v["previous"], arm)
            if inspect(orig, p, body, cfg) != v[arm]:
                raise ValueError("Changed openings")
            before = predictions[j][arm] if generated else source[j]["state"]
            folder = out / f"{j:02d}_{arm}"
            if not (folder / "audit.json").exists():
                if published or folder.exists():
                    raise ValueError("Missing receipt")
                folder.mkdir()
                try:
                    proof = {"xpbd": simulate(folder / "pattern.npz", p, body, cfg)}
                except (ValueError, ArithmeticError, RuntimeError) as exc:
                    proof = {"failure": type(exc).__name__, "message": str(exc)[:200]}
                record_json(folder / "audit.json", json.loads(compact(proof)))
            receipts, state = trial(folder, p, body, cfg, True)
            files.update({folder.name + "/" + k: h for k, h in receipts.items()})
            after = None
            if state:
                check = read(folder / "audit.json")["xpbd"]
                if (check["active"], check["released"]) != (
                    60 * cfg.substeps,
                    180 * cfg.substeps,
                ):
                    raise ValueError("Wrong release")
                opening = inspect(folder, p, body, cfg)
                if opening["states"]["start"] != v[arm]["states"]["start"]:
                    raise ValueError("Changed placement")
                after = {"state": state, "opening": opening}
            rows.append(
                {
                    "rank": i,
                    "arm": arm,
                    "original": {"state": before, "opening": v[arm]},
                    "released": after,
                }
            )
            print(j + 1, arm, "checked" if state else "incomplete", flush=True)
    path = out / ("pilot.json" if first else "results.json")
    if not first and rows[: len(arms)] != read(out / "pilot.json"):
        raise ValueError("Pilot drift")
    extra = {} if first else tables(rows, arms, hip)
    if published:
        if read(path) != rows:
            raise ValueError("Failed replay")
    else:
        record_json(path, rows)
        finish(
            out, "first" if first else "all", {**files, path.name: digest(path)}, extra
        )
    for k, values in extra.items():
        f = out / "all" / k
        if (
            f.read_bytes() != render(values)
            or published
            and f.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Wrong table")
        print(k, digest(f))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--generated", action="store_true")
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))

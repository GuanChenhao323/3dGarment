"""Test delayed equality constraints at multi-copy nodes after the sewing ramp."""

import argparse
import csv
from pathlib import Path

import numpy as np
from audit_skirt_junctions import LOCAL
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from localize_skirt_support import LOCK
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from transfer_role_motion import index, reconstruct
from waist_motion_control import ARMS, HOST, MEAN, REF, Support, measure, opening

from sewable.pipeline.body import load_obj_body, procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import XPBDConfig, build_constraints
from sewable.pipeline.xpbd_warp import simulate_warp

SPEC = Path("docs/skirt-support-results.md")
PARENT = "63c68f1c2bd2ba87197586e33a034e74e65fe3dbf644edd5b07dd4b12384be54"


class Closure(Support):
    def initialize(self, cs, x):
        self.peak = 0.0
        self.groups = []
        for node in np.flatnonzero(np.bincount(cs.node) > 2):
            idx = np.flatnonzero(cs.node == node)
            if np.intersect1d(idx, self.ids).size or (cs.inv_mass[idx] <= 0).any():
                raise ValueError("Conflict with fixture")
            mass = cs.mass[idx]
            if not np.all(mass > 0):
                raise ValueError("Missing mass")
            self.groups.append((idx, mass / mass.sum()))
        if not self.groups:
            raise ValueError("No junction")
        return super().initialize(cs, x)

    def accept(self, x):
        x = super().accept(x)
        if self.steps > 600:
            for idx, w in self.groups:
                y = w @ x[idx]
                self.peak = max(
                    self.peak, float(np.linalg.norm(x[idx] - y, axis=1).max())
                )
                x[idx] = y
        return x


def one(loc, mesh, cs, body, cfg, verify):
    path = loc / "states.npz"
    log = loc / "result.json"
    waist = opening(mesh)
    if not verify and not log.exists():
        loc.mkdir(exist_ok=True)
        if path.exists():
            raise ValueError("Unsealed trajectory")
        fixture = Closure(waist[0], 2400)
        try:
            sim = simulate_warp(mesh.copy(), body, cfg, step_filter=fixture)
            if sim.frames_simulated == 240 and fixture.steps != 2400:
                raise AssertionError("Wrong duration")
            np.savez_compressed(
                path,
                history=np.asarray(sim.positions),
                frames=np.asarray(sim.frames),
                final=sim.final,
                rest=mesh.rest_2d,
                start=mesh.x,
                faces=mesh.faces,
                vertex_panel=mesh.vertex_panel,
            )
            info = {
                "sha256": digest(path),
                "frames": sim.frames_simulated,
                "stopped_by": sim.meta["stopped_by"],
                "static": int(sim.converged),
                "groups": len(fixture.groups),
                "peak_um": round(fixture.peak * 1e6),
            }
        except (ValueError, ArithmeticError, RuntimeError) as e:
            info = {
                "frames": 0,
                "stopped_by": "error",
                "error": str(e)[:240],
                "peak_um": -1,
                "groups": -1,
            }
        record_json(log, info)
    info = read(log)
    if "sha256" in info and digest(path) != info["sha256"]:
        raise ValueError("Changed simulation")
    complete = info["frames"] == 240 and info["stopped_by"] == "frame_cap"
    result = {
        "complete": int(complete),
        "groups": info["groups"],
        "peak_um": info["peak_um"],
    }
    if complete:
        with np.load(path) as f:
            for k, v in (
                ("start", mesh.x),
                ("faces", mesh.faces),
                ("rest", mesh.rest_2d),
                ("vertex_panel", mesh.vertex_panel),
            ):
                np.testing.assert_array_equal(f[k], v)
            res = measure(mesh, body, cs, waist, f["final"], 239, info["static"])
    else:
        res = dict.fromkeys(measure(mesh, body, cs, waist, mesh.x, -1, False), -1)
        res.update(held=0, clean=0)
    return {**result, **res}


def run(root, paired, refs, avatar, first, published):
    src, _, _ = index(root)
    base = root / "skirt_support"
    m, _ = inputs(base, "all", "waist_motion_control")
    inputs(root / "skirt_junction", "all", "audit_skirt_junctions")
    a, _ = inputs(root / "motion_assembly", "all", "assemble_role_motion")
    b, _ = inputs(root / "motion_control", "all", "control_role_motion")
    if (
        digest(root / "skirt_junction/all/done.json") != PARENT
        or digest(base / "all/done.json") != LOCK
        or digest(root / "skirt_local/all/done.json") != LOCAL
        or digest(avatar) != MEAN
        or digest(root / "motion_assembly/all/done.json") != HOST
        or digest(root / "motion_control/all/done.json") != REF
        or digest(paired / "paired.json") != b["paired"]
        or digest(refs) != b["refs"]
        or any(
            digest(Path("sewable") / (k + ".py")) != v for k, v in a["modules"].items()
        )
    ):
        raise ValueError("Changed input")
    cfg = XPBDConfig.from_dict(a["config"])
    with (base / "all/skirtcontrol_final.csv").open() as stream:
        old = {
            (r["arm"], r["avatar"]): r
            for r in csv.DictReader(stream)
            if r["support"] == "held"
        }
    out = root / "skirt_closure"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "parent": PARENT,
        "spec": digest(SPEC),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "waist_motion_control",
                    "localize_skirt_support",
                    "audit_skirt_junctions",
                )
            ),
        },
    }
    if published:
        prev, stored = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Changed definition")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
    pilot = {} if first else inputs(out, "first", Path(__file__).stem)[1]
    designs = {"reference": reference(cohort(paired, refs)[a["rank"] - 1])[0]}
    bodies = {"mean": load_obj_body(avatar, units="auto")}
    if not first:
        cases, _ = reconstruct(root, src, a["rank"])
        designs.update({k: cases[tuple(k.split("_"))][0] for k in ARMS[1:]})
        bodies["capsule"] = procedural_body()
    table = []
    saved = {}
    for arm, p in designs.items():
        mesh = mesh_pattern(p, 25, use_triangle=True)
        mesh.x = place_metadata(mesh, p)
        cs = build_constraints(mesh, cfg)
        for tag, body in bodies.items():
            loc = out / (arm + "_" + tag)
            row = one(loc, mesh, cs, body, cfg, published)
            table.append(
                dict(
                    arm=arm,
                    avatar=tag,
                    **row,
                    **{
                        "old_" + k: int(old[arm, tag][k])
                        for k in (
                            "static",
                            "gap_um",
                            "remote",
                            "strain95_ppm",
                            "inside",
                            "body_hits",
                            "clean",
                        )
                    },
                )
            )
            for file in ("states.npz", "result.json"):
                if (loc / file).exists():
                    saved[loc.name + "/" + file] = digest(loc / file)
            print(
                arm,
                tag,
                row["complete"],
                row["gap_um"],
                row["remote"],
                row["clean"],
                flush=True,
            )
    if any(saved[k] != v for k, v in pilot.items()):
        raise ValueError("Pilot changed")
    name = "skirtclosure_checks.csv"
    part = "first" if first else "all"
    if published:
        if (
            saved != {k: v for k, v in stored.items() if k != part + "/" + name}
            or not render(table)
            == (out / part / name).read_bytes()
            == (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Changed results")
    else:
        finish(out, part, saved, {} if first else {name: table})
    if not first:
        print(name, digest(out / part / name))
    print(part, digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "avatar"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

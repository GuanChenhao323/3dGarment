"""Compare support and avatar changes on four sealed skirt trajectories."""

import argparse
from pathlib import Path

import networkx as nx
import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from control_role_motion import HOST
from diagnose_assembly_stages import intersections
from direct_gather_mode import finish
from hem_bridge_transfer import cloth_contact
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from shared_waist import consensus
from transfer_role_motion import index, reconstruct
from waist_clearance import distance, hull

from sewable.pipeline.body import load_obj_body, procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import XPBDConfig, build_constraints, seam_alignment
from sewable.pipeline.xpbd_warp import simulate_warp

SPEC = Path("docs/waist-motion-control.md")
REF = "f765dafa2451d8d281b0a33f92389bb760bc984d834badbcfbfc808ebe88359b"
MEAN = "f6b2bdf2881b839089a6da06c39e63993a77607939b21522ae906c0131fa54d9"
STAGES = (-1, 10, 40, 60, 80, 239)
CONDITIONS = (
    ("mean", "free"),
    ("capsule", "free"),
    ("capsule", "release"),
    ("capsule", "held"),
    ("mean", "release"),
    ("mean", "held"),
)
ARMS = ("reference", "original_base", "direct_base", "direct_edit")


def opening(mesh):
    sewn = {k for a, b, _ in mesh.stitch_refs for k in (a, b)}
    g = nx.Graph()
    for key, path in mesh.edge_vertices.items():
        if key not in sewn:
            nx.add_path(g, list(map(int, path)), bridge=False)
    for a, b in mesh.all_seam_pairs():
        if a != b and a in g and b in g:
            g.add_edge(int(a), int(b), bridge=True)
    if nx.number_connected_components(g) != 2 or any(d != 2 for _, d in g.degree()):
        raise ValueError("Expected two closed boundaries")
    comp = max(
        nx.connected_components(g), key=lambda c: float(mesh.x[sorted(c), 1].mean())
    )
    ids = [min(comp)]
    while True:
        v = min(k for k in g[ids[-1]] if len(ids) < 2 or k != ids[-2])
        if v == ids[0]:
            break
        ids.append(v)
    if len(ids) != len(comp):
        raise ValueError("Broken loop")
    pairs = np.asarray(list(zip(ids, ids[1:] + ids[:1], strict=True)))
    bridge = np.array([g[a][b]["bridge"] for a, b in pairs])
    a, b = pairs[~bridge].T
    rest = np.linalg.norm(mesh.rest_2d[a] - mesh.rest_2d[b], axis=1).sum()
    if not bridge.any() or rest <= 0:
        raise ValueError("Missing waist bridges")
    return np.asarray(ids), pairs[bridge], float(rest)


class Support:
    def __init__(self, ids, duration):
        self.ids = ids
        self.steps = 0
        self.duration = duration

    def initialize(self, cs, x):
        self.base = x[self.ids, 1].copy()
        self.shared = consensus(cs.node[self.ids], self.base)
        return x

    def accept(self, x):
        self.steps += 1
        if self.steps <= self.duration:
            floor = self.base + min(1.0, self.steps / 200) * (self.shared - self.base)
            x[self.ids, 1] = np.maximum(floor, x[self.ids, 1])
        return x


def winding(loop):
    a = loop[:, [0, 2]]
    b = np.roll(a, -1, axis=0)
    return round(
        float(
            np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)).sum()
            / (2 * np.pi)
        )
    )


def measure(mesh, body, cs, waist, x, frame, static):
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite position")
    ids, bridges, _ = waist
    line = x[ids]
    heights = line[:, 1]
    gap = float(np.linalg.norm(x[bridges[:, 0]] - x[bridges[:, 1]], axis=1).max())
    w = abs(winding(line))
    sd = distance(body, x)
    detailed = frame in (-1, 40, 60, 239)
    remote = intersections(x, mesh, cs.node)[1] if detailed else -1
    contact = (
        cloth_contact(x, mesh.faces, body) if detailed and body.analytic is None else -1
    )
    a, b = mesh.edges().T
    strain = np.abs(
        np.linalg.norm(x[a] - x[b], axis=1)
        / np.maximum(1.0e-9, np.linalg.norm(mesh.rest_2d[a] - mesh.rest_2d[b], axis=1))
        - 1.0
    )
    avg, mx = seam_alignment(x, mesh)
    attached = bool(
        heights.min() >= 850 and heights.max() <= 1350 and w == 1 and gap <= 3
    )
    return {
        "frame": frame,
        "low_um": round(1000 * heights.min()),
        "high_um": round(1000 * heights.max()),
        "mean_um": round(1000 * heights.mean()),
        "drop_um": round(1000 * (mesh.x[:, 1].mean() - x[:, 1].mean())),
        "near": int(sum(np.abs(sd) <= 5)),
        "inside": int(sum(sd < 0)),
        "body_hits": contact,
        "remote": remote,
        "waist_winding": w,
        "bridge_um": round(1000 * gap),
        "held": int(attached),
        "fallen": int(x[:, 1].max() < 0),
        "gap_um": round(1000 * max(mx)),
        "mean_gap_um": round(1000 * np.mean(avg)),
        "strain95_ppm": round(1.0e6 * np.percentile(strain, 95)),
        "static": int(static) if frame == 239 else -1,
        "clean": int(
            frame == 239
            and attached
            and static
            and max(mx) <= 3
            and remote == 0
            and contact <= 0
            and min(sd) >= 0
        ),
    }


def trajectory(loc, mesh, body, cfg, ids, mode, baseline, verify):
    path = loc / "states.npz"
    log = loc / "result.json"
    if baseline is None and not verify and not log.exists():
        loc.mkdir(exist_ok=True)
        if path.exists():
            raise ValueError("Unsealed trajectory")
        steps = {"release": 600, "held": 2400}
        fixture = Support(ids, steps[mode]) if mode in steps else None
        try:
            result = simulate_warp(mesh.copy(), body, cfg, step_filter=fixture)
            completed = (
                result.meta["stopped_by"] == "frame_cap"
                and result.frames_simulated == 240
            )
            if completed and fixture is not None and fixture.steps != 2400:
                raise AssertionError("Incorrect substeps")
            np.savez_compressed(
                path,
                history=np.asarray(result.positions),
                frames=np.asarray(result.frames),
                final=result.final,
                rest=mesh.rest_2d,
                start=mesh.x,
                faces=mesh.faces,
                vertex_panel=mesh.vertex_panel,
            )
            info = {
                "sha256": digest(path),
                "stopped_by": result.meta["stopped_by"],
                "frames_simulated": int(result.frames_simulated),
                "converged": bool(result.converged),
            }
        except (ValueError, RuntimeError, ArithmeticError) as e:
            info = {"stopped_by": "error", "error": str(e)[:240], "frames_simulated": 0}
        record_json(log, info)
    if baseline is not None:
        path, info = baseline
    else:
        info = read(log)
    if "sha256" in info and digest(path) != info["sha256"]:
        raise ValueError("Changed trajectory")
    if info["stopped_by"] != "frame_cap" or info["frames_simulated"] != 240:
        return info, None
    with np.load(path, allow_pickle=False) as f:
        for k, v in [
            ("rest", mesh.rest_2d),
            ("start", mesh.x),
            ("faces", mesh.faces),
            ("vertex_panel", mesh.vertex_panel),
        ]:
            np.testing.assert_array_equal(f[k], v)
        frames = list(f["frames"])
        np.testing.assert_array_equal(
            f["final"].astype(f["history"].dtype), f["history"][frames.index(239)]
        )
        xs = [
            mesh.x,
            *[f["history"][frames.index(j)].astype(float) for j in STAGES[1:-1]],
            f["final"],
        ]
    return info, xs


def run(root, paired, refs, avatar, part, published):
    src, _, _ = index(root)
    gen = root / "motion_assembly"
    ref = root / "motion_control"
    a, af = inputs(gen, "all", "assemble_role_motion")
    b, bf = inputs(ref, "all", "control_role_motion")
    if not (
        digest(gen / "all/done.json") == HOST == b["assembly"]
        and digest(ref / "all/done.json") == REF
        and b["paired"] == digest(paired / "paired.json")
        and b["refs"] == digest(refs)
        and digest(avatar) == MEAN
    ):
        raise ValueError("Wrong source")
    for k, v in a["modules"].items():
        if digest(Path("sewable") / (k + ".py")) != v:
            raise ValueError("Changed simulation module")
    out = root / "skirt_support"
    cfg = XPBDConfig.from_dict(a["config"])
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "avatar": MEAN,
        "reference": REF,
        "generated": HOST,
        "helpers": {
            **a["helpers"],
            **signature(
                (
                    "control_role_motion",
                    "assemble_role_motion",
                    "waist_clearance",
                    "hem_bridge_transfer",
                    "shared_waist",
                    "diagnose_assembly_stages",
                    "transfer_role_motion",
                    "check_plan_evidence",
                )
            ),
        },
    }
    if published:
        old, stored = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Changed protocol")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
    prior = {"reference": "first", "all": "reference"}.get(part)
    earlier = inputs(out, prior, Path(__file__).stem)[1] if prior else {}
    bodies = {"mean": load_obj_body(avatar, units="auto"), "capsule": procedural_body()}
    refs_case = cohort(paired, refs)[a["rank"] - 1]
    designs = {"reference": reference(refs_case)[0]}
    if part == "all":
        cases, _ = reconstruct(root, src, a["rank"])
        for k in ARMS[1:]:
            designs[k] = cases[tuple(k.split("_"))][0]
    saved = {}
    boundary = []
    summary = []
    table = []
    for arm, p in designs.items():
        if arm == "reference":
            folder = ref
            hashes = bf
        else:
            folder = gen / arm
            hashes = {
                k.split("/")[-1]: v for k, v in af.items() if k.startswith(arm + "/")
            }
        for k in ("pattern.npz", "audit.json"):
            if digest(folder / k) != hashes[k]:
                raise ValueError("Wrong capsule baseline")
        base = (folder / "pattern.npz", read(folder / "audit.json")["xpbd"])
        mesh = mesh_pattern(p, 25, use_triangle=True)
        mesh.x = place_metadata(mesh, p)
        cs = build_constraints(mesh, cfg)
        waist = opening(mesh)
        ids, bridges, length = waist
        y = mesh.x[ids, 1]
        mean = bodies["mean"]
        cap = 250 * np.pi + 240
        boundary.append(
            {
                "arm": arm,
                "vertices": mesh.n_vertices,
                "waist_nodes": len(ids),
                "bridges": len(bridges),
                "low_um": round(y.min() * 1000),
                "high_um": round(y.max() * 1000),
                "rest_um": round(length * 1000),
                "capsule_um": round(cap * 1000),
                "section_um": round(hull(mean.vertices, mean.faces, y.mean()) * 1000),
                "capsule_bound_ppm": int(
                    np.floor(((cap - 3 * len(bridges)) / length - 1) * 1e6)
                ),
            }
        )
        for kind, mode in CONDITIONS[:1] if part == "first" else CONDITIONS:
            body = bodies[kind]
            key = f"{arm}_{kind}_{mode}"
            loc = out / key
            baseline = base if kind == "capsule" and mode == "free" else None
            info, positions = trajectory(
                loc, mesh, body, cfg, ids, mode, baseline, published
            )
            for f in ("result.json", "states.npz"):
                if (loc / f).exists():
                    saved[key + "/" + f] = digest(loc / f)
            head = {"arm": arm, "avatar": kind, "support": mode}
            row = dict(
                **head,
                frames=info["frames_simulated"],
                complete=int(positions is not None),
            )
            if positions is not None:
                checks = [
                    measure(mesh, body, cs, waist, x, j, info["converged"])
                    for j, x in zip(STAGES, positions, strict=True)
                ]
                row.update(checks[-1])
                table.extend([{**head, **z} for z in checks])
            else:
                row.update(
                    dict.fromkeys(measure(mesh, body, cs, waist, mesh.x, -1, False), -1)
                )
                row.update(clean=0, held=0)
            print(
                key,
                *(
                    row[k]
                    for k in (
                        "complete",
                        "held",
                        "static",
                        "remote",
                        "body_hits",
                        "gap_um",
                        "drop_um",
                        "clean",
                    )
                ),
                flush=True,
            )
            summary.append(row)
    if any(saved[k] != v for k, v in earlier.items()):
        raise ValueError("Changed earlier run")
    reports = (
        {}
        if part != "all"
        else {
            "skirtcontrol_bounds.csv": boundary,
            "skirtcontrol_final.csv": summary,
            "skirtcontrol_frames.csv": table,
        }
    )
    if published:
        if saved != {k: v for k, v in stored.items() if not k.endswith(".csv")}:
            raise ValueError("Different archive")
    else:
        finish(out, part, saved, reports)
    for k, v in reports.items():
        if (
            published
            and not render(v)
            == (out / "all" / k).read_bytes()
            == (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Different report")
        print(k, digest(out / "all" / k))
    print(part, digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "avatar"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "reference", "published"):
        g.add_argument("--" + k, action="store_true")
    z = p.parse_args()
    run(
        z.root,
        z.paired,
        z.refs,
        z.avatar,
        "first" if z.first else "reference" if z.reference else "all",
        z.published,
    )

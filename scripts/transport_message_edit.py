"""Cross the parent and edited rest shapes with each native triangulation."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from drape_alterations import snapshot
from draw_port_stream import checked
from execute_message_edit import parent, replay
from predict_stitch_program import digest, read, record_json
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import spsolve
from score_drape_alterations import audit, load_arm
from seam_fragments import signature
from trace_message_edit import error

from sewable.gen.stitch_program import compact
from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import (
    check_mesh,
    mesh_pattern,
    points_at_fractions,
    triangle_min_angles,
)
from sewable.pipeline.place import place_metadata
from sewable.pipeline.xpbd import XPBDConfig, build_constraints, simulate


def harmonic(rest, edges, ids, dest):
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated boundary")
    free = np.setdiff1d(np.arange(len(rest)), ids)
    delta = np.zeros_like(rest)
    delta[ids] = dest - rest[ids]
    if len(free):
        matrix = coo_matrix(
            (np.ones(len(edges)), edges.T), shape=(len(rest), len(rest))
        )
        L = laplacian(matrix + matrix.T).tocsr()
        delta[free] = spsolve(L[free][:, free], -(L[free][:, ids] @ delta[ids]))
    if not np.isfinite(delta).all():
        raise ValueError("Unconstrained component")
    result = rest + delta
    result[ids] = dest
    return result


def transport(source, p):
    mesh = source.copy()
    boundary = {}
    for ref, vertices in mesh.edge_vertices.items():
        points = points_at_fractions(
            p.edge(ref), np.arange(len(vertices) - 1) / (len(vertices) - 1)
        )
        for i, v in zip(vertices[:-1], points, strict=True):
            if int(i) in boundary:
                raise ValueError("Ambiguous boundary address")
            boundary[int(i)] = v
    if set(boundary) != set(mesh.boundary):
        raise ValueError("Missing boundary address")
    ids = np.array(sorted(boundary))
    y = np.array([boundary[i] for i in ids])
    x = harmonic(source.rest_2d, mesh.edges(), ids, y)
    mesh.rest_2d = x
    a, b, c = x[mesh.faces].transpose(1, 0, 2)
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (
        b[:, 1] - a[:, 1]
    )
    if det.min() <= 0:
        raise ValueError("Triangle inversion")
    mesh.quality["panels"] = {
        k: {
            **mesh.quality["panels"][k],
            "area_mm2": float(det[mesh.face_panel == i].sum() / 2),
        }
        for i, k in enumerate(mesh.panel_names)
    }
    if check_mesh(mesh, p):
        raise ValueError("Invalid transported triangulation")
    mesh.x = place_metadata(mesh, p)
    return mesh


def transfer_run(mesh, body, cfg, path):
    node = build_constraints(mesh, cfg).node
    xyz = {"start": mesh.x.copy()}

    def capture(i, x, _):
        if i == 39:
            xyz["closed"] = x.copy()
        return False

    result = simulate(mesh, body, cfg, callback=capture)
    if (
        result.frames_simulated != 240
        or result.meta["stopped_by"] != "frame_cap"
        or "closed" not in xyz
    ):
        raise ValueError("Trajectory incomplete")
    xyz["final"] = result.final
    states = {k: snapshot(t, mesh, body, node) for k, t in xyz.items()}
    np.savez_compressed(
        path,
        **xyz,
        faces=mesh.faces,
        rest=mesh.rest_2d,
        node=node,
        pairs=np.vstack(mesh.seam_pairs),
        offsets=np.cumsum([0] + list(map(len, mesh.seam_pairs))),
    )
    with np.load(path, allow_pickle=False) as data:
        audit(data, states, body)
    return {
        "states": states,
        "frames": 240,
        "static": int(result.converged),
        "mesh": digest(path),
    }


def summarize(mesh, source, shape, record, j, target, ref):
    lines = {
        k: float(np.linalg.norm(np.diff(mesh.rest_2d[v], axis=0), axis=1).sum())
        for k, v in mesh.edge_vertices.items()
    }
    row = {
        "arm": source,
        "method": shape,
        "n": 1,
        "vertices": mesh.n_vertices,
        "frames": record["frames"],
        "static": record["static"],
        "rest_um": error(lines, target, ref),
        "min_angle_mdeg": round(
            1000 * float(triangle_min_angles(mesh.rest_2d, mesh.faces).min())
        ),
    }
    for t, s in record["states"].items():
        row[t + "_gap_um"] = round(1000 * s["gap_mean"][j])
        row[t + "_intersection"] = int(s["nonlocal_pairs"])
        row[t + "_inside"] = int(s["inside"])
    return row


def run(root, out, first):
    origin = root / "trace_edit"
    m, base = inputs(origin, "all", "trace_message_edit")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and all(digest(root / k / "all/done.json") == v for k, v in m["source"].items())
    ):
        raise ValueError("Changed experiment")
    i = m["rank"]
    d, e, v, a = [
        checked(root / k, read(root / k / "all/done.json")["files"], i)
        for k in ("messages_draw", "amount_edit", "execute_edit", "audit_edit")
    ]
    p, ops, j = parent(d, e)
    shapes = {"parent": p, "edit": replay(p, v["steps"]["edit"])}
    cfg = XPBDConfig.from_yaml(
        "configs/xpbd_default.yaml",
        backend="warp",
        device="cpu",
        frame_cap=240,
        stop_at_static=False,
        time_cap_s=300.0,
    )
    if m["configuration"] != json.loads(compact(cfg.to_dict())) or any(
        digest(Path("sewable") / (k + ".py")) != v for k, v in m["modules"].items()
    ):
        raise ValueError("Modified physical parameters")
    body = procedural_body()
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "trace_message_edit",
                    "execute_message_edit",
                    "score_drape_alterations",
                    "diagnose_assembly_stages",
                    "drape_alterations",
                    "draw_port_stream",
                )
            ),
            "source": digest(origin / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "transport_message_edit")[1]
    rows = []
    files = {}
    for name in ("parent",) if first else ("parent", "edit"):
        native = mesh_pattern(shapes[name], 25.0, use_triangle=True)
        native.x = place_metadata(native, shapes[name])
        rec = load_arm(
            origin, base, digest(origin / "protocol.json"), name + ".json", body
        )
        with np.load(origin / (name + ".npz"), allow_pickle=False) as data:
            for k, val in (
                ("rest", native.rest_2d),
                ("faces", native.faces),
                ("start", native.x),
                ("pairs", np.vstack(native.seam_pairs)),
            ):
                np.testing.assert_array_equal(data[k], val)
        rows.append(summarize(native, name, name, rec, j, ops[j], a["amount"] * 1.05))
        other = "edit" if name == "parent" else "parent"
        moved = transport(native, shapes[other])
        np.testing.assert_array_equal(moved.faces, native.faces)
        np.testing.assert_array_equal(
            np.vstack(moved.seam_pairs), np.vstack(native.seam_pairs)
        )
        file = name + ".npz"
        meta = name + ".json"
        if pilot and name == "parent":
            if pilot[file] != digest(out / file) or pilot[meta] != digest(out / meta):
                raise ValueError("Pilot changed")
            rec = read(out / meta)["result"]
            with np.load(out / file, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["rest"], moved.rest_2d)
                audit(data, rec["states"], body)
        else:
            rec = transfer_run(moved, body, cfg, out / file)
            record_json(out / meta, {"source": stamp, "arm": name, "result": rec})
        files[meta] = digest(out / meta)
        files[file] = digest(out / file)
        rows.append(summarize(moved, name, other, rec, j, ops[j], a["amount"] * 1.05))
        print("crossed", name, flush=True)
    finish(out, "first" if first else "all", files, {"scores.csv": rows})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

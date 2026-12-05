"""Test whether transferring sleeve mounts changes native assembly on an independently ordered cuff case."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from apply_native_sleeve_edit import apply_edit
from assemble_external_arc_edit import all_caps
from assemble_missed_mixed_gather import inspect_cut, prepare_settings, store
from assemble_routed_seam_memory import BoxMesh
from audit_published_hem_body_contacts import native_avatar
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_draped_branch_pair_areas import panel_ids
from summarize_mixed_export_edits import read as table
from test_external_sleeve_mounts import grade
from test_published_single_gather_edits import atomic_table
from test_versioned_native_programs import render
from transfer_sleeve_mounts import mounted_panels, move_mounts


def select(a):
    plan = read(a.cohort / "protocol.json")
    if plan["external_native"] != "next-six-external-arc-edits-v1":
        raise ValueError("Expected the independent follow-up window")
    for rank, item in enumerate(plan["roster"], 1):
        gid = item["gid"]
        folder = a.data.joinpath(*gid.split("__"))
        spec = folder / (folder.name + "_specification.json")
        if digest(spec) != item["spec"]:
            raise ValueError("Changed registered source")
        doc = read(spec)
        for side in ("left", "right"):
            if len(mounted_panels(doc, side)) > 2:
                return rank, gid, folder, side
    raise ValueError("No sleeve attachments")


def prepare(a, gid, folder, side, rank):
    donor = render(gid, folder, single_side=True)
    with TemporaryDirectory(dir=a.out) as t:
        dest = Path(t) / "old.json"
        subprocess.run(
            [
                sys.executable,
                Path(__file__).with_name("test_external_single_side_edits.py"),
                "render",
                gid,
                folder,
                dest,
            ],
            env={
                **os.environ,
                "PYTHONPATH": str(a.overlay) + os.pathsep + os.environ["PYTHONPATH"],
            },
            check=True,
        )
        older = read(dest)
    if (donor["scipy"], older["scipy"]) != ("1.15.3", "1.14.1") or donor[
        "header"
    ] != older["header"]:
        raise ValueError("Wrong editions")
    base, target = older["exact_repair"], older["exact_" + side]
    before, after = donor["quantized_repair"], donor["quantized_" + side]
    fixed = apply_edit(base, before, after, side)
    moved = move_mounts(fixed, before, after, side)
    members = mounted_panels(base, side)
    expected = {
        r["method"]: r
        for r in table(a.mounts / f"r{rank:03d}.csv")
        if r["donor"] == donor["scipy"] and r["side"] == side
    }
    routes = []
    for method, doc in (
        ("target", target),
        ("fixed_placements", fixed),
        ("transfer_placements", moved),
    ):
        score = grade(doc, target, members, side)["placed_mm"]
        if (
            method != "target"
            and abs(score - float(expected[method]["placed_mm"])) > 1e-7
        ):
            raise ValueError("Different placed cut")
        doc["pattern"]["panel_order"] = sorted(doc["pattern"]["panels"])
        spec = store(a.out, folder.name, doc)
        routes.append({"method": method, "cut": spec.parent.name, "placed_mm": score})
    atomic_table(a.out / "routes.csv", routes)


def centers(spec, resolution, final=False):
    mesh = BoxMesh(str(spec), resolution)
    mesh.load()
    xyz = np.asarray(mesh.vertices) * 10
    if final:
        path = Path(read(spec.parent / "0/drape.json")["final_mesh"])
        if digest(path) != read(spec.parent / "0/registered.json")[
            "mesh"
        ] or not path.resolve().is_relative_to((spec.parent / "0").resolve()):
            raise ValueError("Changed final material mesh")
        # read_obj uses the simulator's native centimetres and returns millimetres.
        from trace_draped_seams import read_obj

        rest, rfaces = read_obj(
            path.with_name(path.name.replace("_sim.obj", "_boxmesh.obj"))
        )
        posed, faces = read_obj(path)
        if not (
            np.array_equal(faces, mesh.faces)
            and np.array_equal(faces, rfaces)
            and np.allclose(rest, xyz, atol=1e-6, rtol=0)
        ):
            raise ValueError("Lost material correspondence")
        xyz = posed
    out = {}
    for name, p in mesh.panels.items():
        local = np.asarray(p.panel_vertices, dtype=float)
        f = np.asarray(p.panel_faces, dtype=int)
        a, b, c = np.moveaxis(local[f], 1, 0)
        ab = b - a
        ac = c - a
        weight = np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
        posed = xyz[panel_ids(mesh, name)]
        out[name] = np.average(posed[f].mean(axis=1), axis=0, weights=weight)
    return out


def run(a):
    rank, gid, folder, side = select(a)
    sim = prepare_settings(a, folder)
    if not (a.out / "protocol.json").exists():
        prepare(a, gid, folder, side, rank)
    plan = a.cohort / "protocol.json"
    record_json(
        a.out / "protocol.json",
        {
            "rank": rank,
            "side": side,
            "selection": "first follow-up published source with stitch-connected attachment, left before right; independent of placement errors and simulation outcomes",
            "settings": digest(a.config),
            "cut_routes": digest(a.out / "routes.csv"),
            "cohort": digest(plan),
            "code": digest(Path(__file__)),
            "measure": "Euclidean separation of corresponding panel centers weighted by flat triangle area after welding and on independently contact-clean cold drapes",
        },
    )
    routes = table(a.out / "routes.csv")
    source = a.out / "cuts" / routes[0]["cut"] / (folder.name + "_specification.json")
    members = mounted_panels(read(source), side)

    def report(final, valid):
        ref = None
        rows = []
        for route in routes:
            method = route["method"]
            usable = valid["target"] and valid[method]
            if usable:
                pos = centers(
                    a.out
                    / "cuts"
                    / route["cut"]
                    / (folder.name + "_specification.json"),
                    a.resolution,
                    final,
                )
            if method == "target":
                ref = pos if usable else None
                continue
            for key in sorted(members):
                rows.append(
                    {
                        "rank": rank,
                        "side": side,
                        "method": method,
                        "panel": key,
                        "attachment": int(
                            key not in {side + "_sleeve_f", side + "_sleeve_b"}
                        ),
                        "valid_pair": int(usable),
                        "center_mm": float(np.linalg.norm(pos[key] - ref[key]))
                        if usable
                        else None,
                    }
                )
        atomic_table(
            a.out / ("settled_centers.csv" if final else "rest_centers.csv"), rows
        )

    if a.prepare_only:
        report(False, {r["method"]: True for r in routes})
        return
    avatar = native_avatar(a.body)
    quality = []
    valid = {}
    for route in routes:
        spec = a.out / "cuts" / route["cut"] / (folder.name + "_specification.json")
        _, row = inspect_cut(spec, a, sim, avatar, reader=all_caps)
        quality.append({"method": route["method"], **row})
        valid[route["method"]] = row["valid"]
        atomic_table(a.out / "assemblies.csv", quality)
    report(True, valid)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "data",
        "cohort",
        "mounts",
        "overlay",
        "reference",
        "system",
        "body",
        "texture",
        "out",
    ):
        p.add_argument(key, type=lambda v: Path(v).resolve())
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())

"""Locate connected sewn components relative to the exact procedural body."""

import argparse
from pathlib import Path

import networkx as nx
import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from discordant_assembly import ARMS, prepare
from discordant_seams import SOURCE
from paired8_transfer import load_sources
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern

PLAN = Path("docs/assembly-height.md")


def bottom(body):
    return float(min(min(a[1], b[1]) - r for a, b, r, _ in body.meta["primitives"]))


def classify(parts, y, floor):
    if len(parts) == 0 or not np.isfinite(y).all():
        raise ValueError("Invalid components")
    n = sum(float(np.max(y[group])) < floor for group in parts)
    return "whole" if n == len(parts) else "partial" if n else "neither"


def heights(folder, obj, floor, expected):
    path = folder / "pattern.npz"
    if digest(path) != read(folder / "audit.json")["xpbd"]["sha256"]:
        raise ValueError("Changed trajectory")
    mesh = mesh_pattern(obj, 25, use_triangle=True)
    graph = nx.Graph()
    graph.add_nodes_from(mesh.panel_names)
    graph.add_edges_from((s.a[0], s.b[0]) for s in obj.stitches)
    parts = [
        np.flatnonzero(
            np.isin(mesh.vertex_panel, [mesh.panel_names.index(x) for x in names])
        )
        for names in nx.connected_components(graph)
    ]
    if sum(map(len, parts)) != len(mesh.vertex_panel) or not all(map(len, parts)):
        raise ValueError("Missing panel vertices")
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(mesh.vertex_panel, data["vertex_panel"])
        f = list(data["frames"])
        start, final = data["start"], data["final"]
        history = data["history"]
        np.testing.assert_array_equal(
            history[f.index(239)], final.astype(history.dtype)
        )
        if (
            round(1000 * float(start[:, 1].mean() - final[:, 1].mean()))
            != expected["drop_um"]
        ):
            raise ValueError("Changed displacement")
        result = {
            "start": classify(parts, start[:, 1], floor),
            "f40": classify(parts, history[f.index(40), :, 1], floor),
            "final": classify(parts, final[:, 1], floor),
            "components": len(parts),
        }
    return result


def tables(rows):
    vals = []
    for cohort, g in (
        ("all", rows),
        ("additional", [r for r in rows if not r["previous"]]),
    ):
        for step in ("start", "f40", "final"):
            for method in ("verified", "unverified"):
                z = [r[method][step] for r in g]
                vals.append(
                    {
                        "cohort": cohort,
                        "stage": step,
                        "method": method,
                        "n": len(g),
                        **{k: z.count(k) for k in ("whole", "partial", "neither")},
                        "changed_pairs": sum(
                            r["verified"][step] != r["unverified"][step] for r in g
                        ),
                    }
                )
    reasons = []
    for status in ("whole", "partial", "neither"):
        g = [r for r in rows if r["unverified"]["final"] == status]
        reasons.append(
            {
                "final": status,
                "n": len(g),
                "over_only": sum(r["over"] and r["t2"] for r in g),
                "t2_fail_only": sum(not r["over"] and not r["t2"] for r in g),
                "over_and_t2_fail": sum(r["over"] and not r["t2"] for r in g),
                "other": sum(not r["over"] and r["t2"] for r in g),
            }
        )
    return {"assembly_height.csv": vals, "assembly_failures.csv": reasons}


def run(val, adr, refs, root, first, published):
    meta, _, prepare_pair = prepare(val, adr, refs, root)
    folder = root / "discordant_assembly"
    prior, files = inputs(folder, "all", "discordant_assembly")
    if (
        prior != meta
        or digest(folder / "all/done.json") != SOURCE
        or any(digest(folder / k) != v for k, v in files.items())
    ):
        raise ValueError("Changed study")
    data = read(folder / "outcomes.json")
    _, get, *_ = load_sources(val, adr, refs)
    floor = bottom(procedural_body())
    out = root / "assembly_height"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "source": SOURCE,
        "plan": digest(PLAN),
        "floor_mm": floor,
        "helpers": signature(
            ("discordant_assembly", "discordant_seams", "paired8_transfer")
        ),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        prev, files = inputs(out, "all" if published else "first", Path(__file__).stem)
        if prev != stamp or any(digest(out / k) != v for k, v in files.items()):
            raise ValueError("Prior records changed")
    rows = []
    for j, p in enumerate(data[:1] if first else data):
        i = p["rank"]
        _, grade, _ = get(i)
        objs = prepare_pair(i)
        row = {"rank": i, "previous": p["previous"]}
        for arm in ARMS:
            loc = (
                root / "paired8_assembly" / ("parent" if arm == "emitted" else arm)
                if p["previous"]
                else folder / f"{j:02d}_{arm}"
            )
            status = "verified" if p["winner"] == arm else "unverified"
            row[status] = heights(loc, objs[arm], floor, p[arm])
            r = grade["results"]["program_" + arm]
            if r["verified"] != int(status == "verified"):
                raise ValueError("Mismatched grade")
            if not r["verified"]:
                row.update(over=int(r["over"] > 0), t2=int(r["t2"]))
        if row["verified"]["components"] != row["unverified"]["components"]:
            raise ValueError("Changed components")
        rows.append(row)
    path = out / ("pilot.json" if first else "results.json")
    if not first and rows[:1] != read(out / "pilot.json"):
        raise ValueError("Pilot drift")
    extra = {} if first else tables(rows)
    if published:
        if read(path) != rows:
            raise ValueError("Failed replay")
    else:
        record_json(path, rows)
        finish(out, "first" if first else "all", {path.name: digest(path)}, extra)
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
    g = p.add_mutually_exclusive_group()
    for opt in ("first", "published"):
        g.add_argument("--" + opt, action="store_true")
    run(**vars(p.parse_args()))

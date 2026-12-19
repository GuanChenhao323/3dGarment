"""Track free boundary loops through saved XPBD trajectories."""

import argparse
import itertools
from collections import Counter
from pathlib import Path
from statistics import median

import networkx as nx
import numpy as np
from audit_assembly_height import bottom
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from discordant_assembly import ARMS, prepare
from discordant_references import HEIGHT
from discordant_seams import SOURCE
from paired8_transfer import load_sources, reference
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.xpbd import build_constraints, gravity_scale_at

PLAN = Path("docs/assembly-openings.md")
REF = "756887c2fb8e23de59d37a6c3ba6b5d36d701bc81bc266d20ad9ce02e86b35e0"
METHODS = ("source", *ARMS)


def loops(mesh, node):
    def edges(seq):
        return (tuple(sorted((int(i), int(j)))) for i, j in itertools.pairwise(seq))

    counts = Counter(e for f in mesh.faces for e in edges([*f, f[0]]))
    seams = {e for pairs in mesh.seam_pairs for line in pairs.T for e in edges(line)}
    if max(counts.values()) > 2 or any(counts[e] != 1 for e in seams):
        return None
    graph = nx.MultiGraph()
    for (a, b), n in counts.items():
        if n == 1 and (a, b) not in seams:
            graph.add_edge(
                node[a],
                node[b],
                mm=float(np.linalg.norm(mesh.rest_2d[a] - mesh.rest_2d[b])),
            )
    if any(d != 2 for _, d in graph.degree):
        return None
    result = []
    for comp in nx.connected_components(graph):
        g = graph.subgraph(comp)
        walk = [a for a, b in nx.eulerian_circuit(g, source=min(comp))]
        groups = [np.flatnonzero(node == k) for k in walk]
        result.append((groups, sum(d["mm"] for a, b, d in g.edges(data=True))))
    return result


def winding(xz):
    xz = np.asarray(xz, float)
    other = np.roll(xz, -1, axis=0)
    cross = xz[:, 0] * other[:, 1] - xz[:, 1] * other[:, 0]
    dot = (xz * other).sum(1)
    if len(xz) < 3 or np.any((np.abs(cross) < 1e-8) & (dot <= 0)):
        return None
    return abs(round(float(np.arctan2(cross, dot).sum() / (2 * np.pi))))


def describe(x, groups, floor):
    y = float(x[:, 1].max())
    d = {"top": y, "below": y < floor, "height": None, "gap": None, "turns": None}
    if groups:
        centers = np.stack([x[idx].mean(0) for idx in groups])
        gap = max(
            float(np.linalg.norm(x[idx] - c, axis=1).max())
            for idx, c in zip(groups, centers)
        )
        d.update(
            height=float(centers[:, 1].mean()),
            gap=gap,
            turns=winding(centers[:, [0, 2]]),
        )
    return d


def highest(mesh, node, x):
    found = loops(mesh, node)
    if not found:
        return [], None, None if found is None else 0
    groups, mm = max(
        found, key=lambda item: np.mean([x[idx, 1].mean() for idx in item[0]])
    )
    return groups, mm, len(found)


def inspect(folder, obj, body, cfg):
    path = folder / "pattern.npz"
    if digest(path) != read(folder / "audit.json")["xpbd"]["sha256"]:
        raise ValueError("Changed trajectory")
    mesh = mesh_pattern(obj, 25, use_triangle=True)
    with np.load(path, allow_pickle=False) as z:
        for arr, name in (
            (mesh.vertex_panel, "vertex_panel"),
            (mesh.rest_2d, "rest"),
            (mesh.faces, "faces"),
        ):
            np.testing.assert_array_equal(arr, z[name])
        x = z["start"]
        frames = z["frames"].tolist()
        hist = z["history"]
        if (
            frames != [*range(0, 240, 10), 239]
            or len(hist) != len(frames)
            or not np.isfinite(hist).all()
        ):
            raise ValueError("Incomplete trajectory")
        np.testing.assert_array_equal(hist[-1], z["final"].astype(hist.dtype))
    node = build_constraints(mesh, cfg, x0_mm=x).node
    groups, mm, n = highest(mesh, node, x)
    samples = {
        str(f): describe(a.astype(float), groups, bottom(body))
        for f, a in zip(["start", *frames], [x, *hist])
    }
    return {
        "loops": n,
        "length": mm,
        "states": samples,
        "loss": next((k for k, v in samples.items() if v["below"]), None),
    }


def tables(rows, lm):
    table = []
    for fallen in (True, False):
        for arm in METHODS:
            g = [r[arm] for r in rows if r["fallen"] == fallen]
            for f in ("start", "30", "40", "60", "239"):
                s = [v["states"][f] for v in g]

                def med(itr):
                    z = [v for v in itr if v is not None]
                    return round(median(z), 1) if z else ""

                table.append(
                    {
                        "cohort": "fallen" if fallen else "remaining",
                        "method": arm,
                        "frame": f,
                        "n": len(g),
                        "ambiguous": sum(v["loops"] is None for v in g),
                        "openings": sum(bool(v["loops"]) for v in g),
                        "wound": sum(bool(d["turns"]) for d in s),
                        "undefined": sum(d["turns"] is None for d in s),
                        "below_waist": sum(
                            d["height"] is not None and d["height"] < lm["waist_y"]
                            for d in s
                        ),
                        "below_hip": sum(
                            d["height"] is not None and d["height"] < lm["hip_y"]
                            for d in s
                        ),
                        "shoulder": sum(d["top"] >= lm["shoulder_y"] for d in s),
                        "below_body": sum(d["below"] for d in s),
                        "median_cut_mm": med(v["length"] for v in g),
                        "median_height_mm": med(d["height"] for d in s),
                        "median_top_mm": med(d["top"] for d in s),
                        "median_closure_radius_mm": med(d["gap"] for d in s),
                    }
                )
    return {"assembly_openings.csv": table}


def archived(root):
    for folder, code, h in (
        ("discordant_assembly", "discordant_assembly", SOURCE),
        ("assembly_height", "audit_assembly_height", HEIGHT),
        ("discordant_references", "discordant_references", REF),
    ):
        path = root / folder
        _, idx = inputs(path, "all", code)
        if digest(path / "all/done.json") != h or any(
            digest(path / k) != v for k, v in idx.items()
        ):
            raise ValueError("Archive drift")
    return read(root / "discordant_references/results.json")


def location(root, j, old, arm):
    if old:
        return (
            root
            / "paired8_assembly"
            / {"source": "reference", "emitted": "parent", "procedure": "procedure"}[
                arm
            ]
        )
    if arm == "source":
        return root / "discordant_references" / f"source_{j:02d}"
    return root / "discordant_assembly" / f"{j:02d}_{arm}"


def run(val, adr, refs, root, first, published):
    meta, cfg, pair = prepare(val, adr, refs, root)
    data = archived(root)
    if sorted(v["rank"] for v in data) != [i for i, k in meta["selected"]] or [
        v["rank"] for v in data if v["previous"]
    ] != [meta["example"]]:
        raise ValueError("Selection drift")
    if [gravity_scale_at(f, cfg) for f in (30, 40, 60)] != [0, 0.05, 1]:
        raise ValueError("Gravity drift")
    truth = load_sources(val, adr, refs)[-1]
    body = procedural_body()
    out = root / "assembly_openings"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "study": meta,
        "plan": digest(PLAN),
        "archives": [SOURCE, HEIGHT, REF],
        "helpers": signature(
            (
                "discordant_references",
                "audit_assembly_height",
                "discordant_assembly",
                "paired8_transfer",
            )
        ),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        prev, files = inputs(out, "all" if published else "first", Path(__file__).stem)
        if prev != stamp or any(digest(out / k) != v for k, v in files.items()):
            raise ValueError("Prior records changed")
    rows = []
    for j, v in enumerate(data[:1] if first else data):
        i = v["rank"]
        objs = {"source": reference(truth[i - 1])[0], **pair(i)}
        fallen = v["source"]["final"] == "whole"
        row = {"rank": i, "fallen": fallen, "previous": v["previous"]}
        for arm in METHODS:
            result = inspect(
                location(root, j, v["previous"], arm), objs[arm], body, cfg
            )
            if result["states"]["239"]["below"] != fallen:
                raise ValueError("Loss mismatch")
            row[arm] = result
        rows.append(row)
    path = out / ("pilot.json" if first else "results.json")
    if not first and rows[:1] != read(out / "pilot.json"):
        raise ValueError("Pilot drift")
    extra = {} if first else tables(rows, body.landmarks)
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

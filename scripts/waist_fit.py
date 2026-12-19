"""Check material opening length against the exact procedural torso."""

import argparse
import itertools
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
from audit_assembly_openings import archived, highest, location, winding
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from discordant_assembly import prepare
from paired8_transfer import load_sources, reference
from predict_stitch_program import digest, read, record_json
from released_waist import BASE, retained, verify
from seam_fragments import signature

from sewable.pipeline.body import procedural_body
from sewable.pipeline.mesh import mesh_pattern
from sewable.pipeline.xpbd import build_constraints

PLAN = Path("docs/waist-fit.md")
RELEASE = "60e174d1c031b070afb41c1ab101e78cefb9c4504b2f85905b2e334f2fce6243"


def torso(body):
    rows = [
        (a, b, r)
        for a, b, r, n in body.meta["primitives"]
        if n in ("torso_r", "torso_l")
    ]
    (a, b, r), (c, d, s) = rows
    centers = np.array([a, c])[:, [0, 2]]
    low, high = max(a[1], c[1]), min(b[1], d[1])
    if (
        low >= high
        or r != s
        or not (np.linalg.norm(centers, axis=1) < r).all()
        or not np.array_equal(centers, np.array([b, d])[:, [0, 2]])
    ):
        raise ValueError("Expected two overlapping vertical cylinders")
    bound = 2 * np.linalg.norm(centers[1] - centers[0]) + 2 * np.pi * r
    return centers, low, high, r, float(bound)


def clearance(loop, center, r):
    start = np.asarray(loop, float) - center
    v = np.roll(start, -1, axis=0) - start
    t = (-(start * v).sum(1) / np.maximum((v * v).sum(1), 1e-20)).clip(0, 1)
    return float(np.linalg.norm(start + v * t[:, None], axis=1).min() - r)


def material(mesh, node, groups):
    def key(a, b):
        return min(a, b), max(a, b)

    def pairs(x):
        return (key(a, b) for a, b in itertools.pairwise(x))

    counts = Counter(pair for face in mesh.faces for pair in pairs([*face, face[0]]))
    seams = {
        pair for seam in mesh.seam_pairs for line in seam.T for pair in pairs(line)
    }
    ids = [node[g[0]] for g in groups]
    want = Counter(pairs([*ids, ids[0]]))
    edges = [
        (i, j)
        for (i, j), n in counts.items()
        if n == 1 and (i, j) not in seams and key(node[i], node[j]) in want
    ]
    if Counter(key(node[i], node[j]) for i, j in edges) != want:
        raise ValueError("Missing or repeated segments")
    return np.array(edges)


def fit(folder, obj, body, cfg, prior):
    mesh = mesh_pattern(obj, 25, use_triangle=True)
    centers, lo, hi, r, bound = torso(body)
    with np.load(folder / "pattern.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(mesh.faces, z["faces"])
        np.testing.assert_array_equal(mesh.rest_2d, z["rest"])
        start = z["start"]
        frames = list(z["frames"])
        hist = z["history"]
    node = build_constraints(mesh, cfg, x0_mm=start).node
    groups, mm, _ = highest(mesh, node, start)
    if not groups or mm != prior["length"]:
        raise ValueError("Opening changed")
    a, b = material(mesh, node, groups).T

    def length(x):
        return float(np.linalg.norm(x[a] - x[b], axis=1).sum())

    np.testing.assert_allclose(mm, length(mesh.rest_2d), rtol=1e-10)
    out = {"rest": mm, "required": 100 * (bound / mm - 1), "frames": {}}
    for f in ("40", "60", "239"):
        x = hist[frames.index(int(f))].astype(float)
        mids = np.stack([x[g].mean(0) for g in groups])
        loop = mids[:, [0, 2]]
        sep = min(clearance(loop, c, r) for c in centers)
        wrapped = bool(winding(loop))
        slab = bool((mids[:, 1] >= lo).all() and (mids[:, 1] <= hi).all())
        valid = slab and wrapped and sep >= 0
        state = prior["states"][f]
        if state["turns"] != winding(loop) or (
            valid
            and np.linalg.norm(np.roll(loop, 1, axis=0) - loop, axis=1).sum()
            < bound - 1e-6
        ):
            raise ValueError("Winding or bound error")
        out["frames"][f] = {
            "slab": slab,
            "surround": slab and wrapped,
            "valid": valid,
            "clearance": sep if slab else None,
            "gap": state["gap"],
            "extension": 100 * (length(x) / mm - 1),
            "retained": retained(state, body.landmarks["hip_y"]),
        }
    return out


def tables(rows):
    result = []

    def med(seq):
        return round(median(seq), 3)

    for arm in ("source", "released", "emitted", "procedure"):
        g = [row[arm] for row in rows]
        for f in ("40", "60", "239"):
            s = [v["frames"][f] for v in g]
            result.append(
                {
                    "method": arm,
                    "frame": f,
                    "n": len(g),
                    "short": sum(v["required"] > 0 for v in g),
                    "median_rest_mm": med(v["rest"] for v in g),
                    "min_required_pct": round(min(v["required"] for v in g), 3),
                    "median_required_pct": med(v["required"] for v in g),
                    "median_extension_pct": med(v["extension"] for v in s),
                    "median_closure_radius_mm": med(v["gap"] for v in s),
                    "in_slab": sum(v["slab"] for v in s),
                    "in_slab_wound": sum(v["surround"] for v in s),
                    "in_slab_wound_clear": sum(v["valid"] for v in s),
                }
            )
    pairs = []
    for f in ("40", "60", "239"):
        flags = Counter(
            (
                r["source"]["frames"][f]["retained"],
                r["released"]["frames"][f]["retained"],
            )
            for r in rows
        )
        pairs.append(
            {
                "frame": f,
                "n": len(rows),
                "both": flags[True, True],
                "gain": flags[False, True],
                "loss": flags[True, False],
                "neither": flags[False, False],
            }
        )
    return {"waist_fit.csv": result, "waist_pairs.csv": pairs}


def run(val, adr, refs, root, first, published):
    meta, cfg, pair = prepare(val, adr, refs, root)
    archived(root)
    base = root / "assembly_openings"
    exp = root / "released_waist"
    if (
        verify(base, "audit_assembly_openings") != BASE
        or verify(exp, "released_waist") != RELEASE
    ):
        raise ValueError("Archive drift")
    data = read(base / "results.json")
    new = read(exp / "results.json")
    truth = load_sources(val, adr, refs)[-1]
    body = procedural_body()
    out = root / "waist_fit"
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "study": meta,
        "plan": digest(PLAN),
        "archives": [BASE, RELEASE],
        "helpers": signature(
            (
                "released_waist",
                "audit_assembly_openings",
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
        if new[j]["rank"] != i or new[j]["original"]["opening"] != v["source"]:
            raise ValueError("Pair drift")
        obj = reference(truth[i - 1])[0]
        row = {"rank": i}
        for arm, p in {"source": obj, **pair(i)}.items():
            row[arm] = fit(location(root, j, v["previous"], arm), p, body, cfg, v[arm])
        row["released"] = fit(
            exp / f"{j:02d}_source", obj, body, cfg, new[j]["released"]["opening"]
        )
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

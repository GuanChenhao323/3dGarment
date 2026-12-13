"""Read only the external references selected in the blind image manifest."""

import itertools
from collections import Counter

import numpy as np
from anonymous_pattern import supervision
from draw_external_fronts import folder
from edge_program import meta
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from predict_stitch_program import digest, read
from score_anonymous_beam import shape
from score_coupled_images import displacement
from score_stitch_program import parse_output
from solve_local_seam_graph import residual
from stitch_topology import contour_key, decoded, structure

from sewable.core.pattern import load_garmentcode
from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.gen.stitch_program import compact, expand


def unsigned(graph):
    sizes, seams = graph
    return sizes, [(a, b, 0) for a, b, _ in seams]


def key(graph):
    return contour_key(*unsigned(graph))


def train(data, paired):
    meta = read(data / "protocol.json")
    path = data / "shapes.npz"
    if (
        meta["paired"] != paired
        or meta["pilot"]
        or meta["files"][path.name] != digest(path)
    ):
        raise ValueError("Wrong training archive")
    with np.load(path, allow_pickle=False) as z:
        offsets = z["offsets"]
        tokens = z["steps"][:, 0]
    if len(offsets) != 10001 or offsets[0] != 0 or offsets[-1] != len(tokens):
        raise ValueError("Incomplete training inventory")
    streams = {bytes(tokens[a:b].tolist()) for a, b in itertools.pairwise(offsets)}
    return {key(shape(list(t))) for t in streams}


def cycle(panel):
    follow = {a: i for i, (a, b) in enumerate(panel.endpoints)}
    if len(follow) != len(panel.edges) or len(panel.edges) != len(panel.vertices):
        raise ValueError("Noncyclic boundary")
    indices = [0]
    for _ in range(len(panel.edges) - 1):
        indices.append(follow[panel.endpoints[indices[-1]][1]])
    if (
        len(set(indices)) != len(indices)
        or follow[panel.endpoints[indices[-1]][1]] != 0
    ):
        raise ValueError("More than one boundary")
    return indices


def represent(gt):
    # Purely 2D. Pose, flip and type placeholders are not reference labels.
    panels = []
    indices = {}
    lengths = []
    original = []
    for name, p in sorted(gt.panels.items()):
        pts = []
        edges = []
        for i, j in enumerate(cycle(p)):
            e = p.edges[j]
            indices[name, j] = [name, i]
            pts.append(p.vertices[p.endpoints[j][0]].tolist())
            if e.kind == "line":
                edges.append(["line"])
            elif e.kind == "quadratic":
                offset = e.pts[1] - 0.5 * (e.pts[0] + e.pts[-1])
                edges.append(["quad", offset.tolist()])
            else:
                raise ValueError("Unsupported source curve")
            lengths.append(e.length())
            original.append(e)
        panels.append({"name": name, "verts": pts, "edges": edges, "place": [0] * 6})
    seams = sorted([[indices[s.a], indices[s.b], 0] for s in gt.stitches])
    obj = {
        "panels": panels,
        "stitches": seams,
        "meta": meta(panels, seams),
        "relations": [0] * len(seams),
    }
    rebuilt, tokens, *_ = supervision(obj)
    if key(shape(tokens)) != key(decoded(gt)) or key(structure(rebuilt)) != key(
        decoded(gt)
    ):
        raise ValueError("Changed contour or partner in round trip")
    p = parse_output(compact(rebuilt), "geometry")[0]
    end = [e.length() for _, v in sorted(p.panels.items()) for e in v.edges]
    if len(end) != len(lengths) or not np.allclose(lengths, end, atol=1e-7, rtol=0):
        raise ValueError("Changed lengths")
    for e, h in zip(
        original, (e for _, v in sorted(p.panels.items()) for e in v.edges), strict=True
    ):
        if e.kind != h.kind or not np.allclose(e.pts, h.pts, atol=1e-7, rtol=0):
            raise ValueError("Changed endpoints or curve controls")
    return len(tokens)


def jacket(g):
    expected = Counter({("back", "front_left"): 2, ("back", "front_right"): 2})
    seams = Counter(tuple(sorted((s.a[0], s.b[0]))) for s in g.stitches)
    return set(g.panels) == {"back", "front_left", "front_right"} and seams == expected


def reference(c):
    path = folder(c) / "specification.json"
    if not path.is_file():
        return None, None, "missing"
    source = digest(path)
    try:
        doc = read(path)
        g = load_garmentcode(doc, derive_flip=False)
        if len(g.stitches) != len(doc["pattern"]["stitches"]):
            raise ValueError("Dropped source stitch")
        if not g.stitches or any(not p.is_loop() for p in g.panels.values()):
            raise ValueError("Invalid source")
        key(decoded(g))
    except (ValueError, IndexError, KeyError, TypeError) as e:
        return None, source, str(e)
    return g, source, None


def coverage(g, row, known):
    if g is None:
        return {"reference": 0}
    data = decoded(g)
    target = key(data)
    out = {
        "reference": 1,
        "known": int(target in known),
        "source_cut": int(not failures(g)),
        "jacket": int(jacket(g)),
        "gt_panels": len(g.panels),
        "gt_links": len(g.stitches),
    }
    try:
        out.update(actions=represent(g), roundtrip=1)
    except (ValueError, IndexError, KeyError, TypeError) as e:
        out.update(actions=0, roundtrip=0, reason=str(e))
    available = []
    for cand in row["beam"]:
        a = shape(cand["actions"])
        available.append(
            {
                "panel_count": int(len(a[0]) == len(g.panels)),
                "both_counts": int(
                    len(a[0]) == len(g.panels) and len(a[1]) == len(g.stitches)
                ),
                "exact": int(key(a) == target),
            }
        )
    best = available[row["pick"]] if available else {}
    for k in ("panel_count", "both_counts", "exact"):
        out["beam_" + k] = max((v[k] for v in available), default=0)
        out[k] = best.get(k, 0)
    return out


def draw(row, m):
    if row["status"] != "ok":
        return None, "rejected", {}
    group = "free" if m in ("raw", "post", "fixed") else m
    draft = row["drafts"][group]
    if draft["status"] != "ok":
        return None, "rejected", {}
    obj = draft["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    if key(decoded(p)) != key(shape(row["beam"][row["pick"]]["actions"])):
        raise ValueError("Graph changed in rendering")
    q = p
    if m != "raw":
        step = row["steps"][m]
        if step["status"] != "ok":
            return None, "failed", {}
        q = restore(p, **step["step"])
    motion = displacement(p, q)
    if motion > 10.00001:
        raise ValueError("Exceeded projection budget")
    codes = row["rules"] if m in ("fixed", "separate") else [0] * len(p.stitches)
    ops = expand(obj, codes)
    return (
        q,
        "ok",
        {
            "generated_links": len(ops),
            "cut": int(not failures(q)),
            "gathers": sum(t[0] == "gather" for t in ops),
            "self_over": sum(int(residual(q, t) > 3) for t in ops) if m != "raw" else 0,
            "motion_um": round(motion * 1000),
        },
    )


def fidelity(q, g):
    if q is None or g is None:
        return {
            "scored": 0,
            "iou_ppm": 0,
            "cd_um": 0,
            "f1_ppm": 0,
            "matched": 0,
            "complete": 0,
        }
    metric = panel_iou_cd(q, g)
    f = stitch_f1(q, g, matching=metric)
    return {
        "scored": 1,
        "iou_ppm": round(metric["iou_mean"] * 1e6),
        "cd_um": round(metric["cd_mm_mean"] * 1000),
        "f1_ppm": round(f["f1"] * 1e6),
        "matched": f["tp"],
        "complete": int(f["tp"] == len(q.stitches) == len(g.stitches)),
    }

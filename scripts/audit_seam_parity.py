"""Check orientable gluing, transported seam flags and rest mesh constraints."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from check_sewn_map import SOURCES, ring
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_stronger import RECEIPTS
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from sewable.core.pattern import derive_flips_from_placement
from sewable.gen.stitch_program import compact
from sewable.pipeline.mesh import mesh_pattern

PLAN = Path("docs/seam-parity.md")
LOCK = "1d2e5d2bb8971fb59c1861755aa521f182a1d334f2bb48604acbda7179eb26da"
SOURCES = {**SOURCES, "sewn_map_audit": "check_sewn_map", "stronger": "draw_stronger"}


def signs(equations):
    adj = defaultdict(list)
    for u, v, r in equations:
        adj[u].append((v, r))
        adj[v].append((u, r))
    x = {}
    cost = 0
    for root in adj:
        if root in x:
            continue
        x[root] = 0
        stack = [root]
        for a in stack:
            for b, r in adj[a]:
                if b not in x:
                    x[b] = x[a] ^ r
                    stack.append(b)
                elif x[b] != x[a] ^ r:
                    return False, None
        ones = sum(x[v] for v in stack)
        cost += min(ones, len(stack) - ones)
    return True, cost


def parity(p):
    ring(p)
    return int(signs((s.a[0], s.b[0], int(not s.flip)) for s in p.stitches)[0])


def transport(p, gt, links):
    targets = {
        tuple(sorted((tuple(s.a), tuple(s.b)))): bool(s.flip) for s in gt.stitches
    }
    if not len(targets) == len(gt.stitches) == len(p.stitches) == len(links):
        raise ValueError("Missing assignment")
    result = []
    for i, v in enumerate(links):
        if v["source"] != "gt_match" or v["stitch"] != i:
            raise ValueError("Unmatched stitch")
        result.append(targets.pop(tuple(sorted(map(tuple, v["gt"])))))
    return result


def pairing_delta(aa, bb, flipped):
    if not (
        aa.shape == bb.shape
        and len(aa) >= 2
        and aa.shape[1:] == (2,)
        and np.array_equal(aa[:, 0], bb[:, 0])
        and np.array_equal(aa[:: -1 if flipped else 1, 1], bb[:, 1])
    ):
        raise ValueError("Unexpected mesh correspondence")
    changed = aa[:, 1] != bb[:, 1]
    return {
        "nodes": len(aa),
        "changed": int(sum(changed)),
        "ends": int(sum(changed[[0, -1]])),
    }


def mesh_change(p, flags):
    q = p.copy()
    for s, f in zip(q.stitches, flags, strict=True):
        s.flip = f
    try:
        a, b = [mesh_pattern(obj, 25, use_triangle=True) for obj in (p, q)]
    except (
        ArithmeticError,
        ValueError,
        RuntimeError,
        KeyError,
        AssertionError,
        ImportError,
    ) as e:
        return {"error": type(e).__name__}
    if not all(
        np.array_equal(getattr(a, k), getattr(b, k))
        for k in ("rest_2d", "faces", "vertex_panel", "face_panel")
    ):
        raise ValueError("Changed rest mesh")
    affected = []
    all_nodes = 0
    for i, (v, w, s, f) in enumerate(
        zip(a.seam_pairs, b.seam_pairs, p.stitches, flags, strict=True)
    ):
        delta = pairing_delta(v, w, s.flip != f)
        all_nodes += len(v)
        if s.flip != f:
            affected.append({"index": i, **delta})
    return {
        "affected": affected,
        "all_nodes": all_nodes,
        "vertices": len(a.rest_2d),
        "triangles": len(a.faces),
    }


def evaluate(data, sig, ref):
    m, r, g, c, w, old, b = data
    if (
        not all(old["input"][k] == sig[k] for k in old["input"])
        or r["input"]["stronger"] != sig["stronger"]
        or old["vote"] != ("no_ease" if w["margins"]["both"] > 0 else "strong")
    ):
        raise ValueError("Unlinked map")
    arm = old["vote"]
    x = c["drawings"]["no_ease"]["geometry"]
    y = b["drawing"]["geometry"]
    if x["stitches"] != y["stitches"]:
        raise ValueError("Different predictions")
    p = parse_output(compact(y if arm == "strong" else x), "geometry")[0]
    gt = reference(ref)[0]
    row = {
        "tags": m["tags"],
        "vote": arm,
        "pred": parity(p),
        "gt": parity(gt),
        "support": ["all"],
    }
    if arm not in old["scores"]:
        return row
    z = old["scores"][arm]
    row["support"].extend(k for k in ("complete", "clean", "together") if z[k])
    trace = r["trace"] if arm == "strong" else g["traces"][arm]
    flags = transport(p, gt, trace["correspondence"])
    bad = [int(s.flip != f) for s, f in zip(p.stitches, flags, strict=True)]
    if sum(bad) != z["flip_bad"]:
        raise ValueError("Different direction disagreements")
    possible, n = signs(
        (s.a[0], s.b[0], v) for s, v in zip(p.stitches, bad, strict=True)
    )
    placed = p.copy()
    for s in placed.stitches:
        s.flip_source = "unavailable"
    valid = derive_flips_from_placement(placed)
    guessed = [
        s.flip if s.flip_source == "placement" else None for s in placed.stitches
    ]
    if valid != sum(v is not None for v in guessed):
        raise ValueError("Missing placement")
    row.update(
        {
            "seams": len(bad),
            "bad": sum(bad),
            "consistent": int(possible),
            "reorient": n,
            "missing": len(bad) - valid,
            "baselines": {},
        }
    )
    for k, values in (("placement", guessed), ("reverse", [True] * len(bad))):
        new = [
            int(a != f) if a is not None else e
            for a, f, e in zip(values, flags, bad, strict=True)
        ]
        row["baselines"][k] = {
            "bad": sum(new),
            "corrected": sum(v and not t for v, t in zip(bad, new, strict=True)),
            "introduced": sum(t and not v for v, t in zip(bad, new, strict=True)),
        }
    if z["together"] and sum(bad):
        row["mesh"] = mesh_change(p, flags)
    return row


def tables(rows):
    checks = []
    baseline = []
    for tag, n in (("all", 500), ("complete", 183), ("clean", 119), ("together", 94)):
        v = [r for r in rows if tag in r["support"]]
        if len(v) != n:
            raise ValueError("Wrong support")
        checks.append(
            {
                "support": tag,
                "n": n,
                "conflict": sum(1 - r["pred"] for r in v),
                "target_conflict": sum(1 - r["gt"] for r in v),
                "both_conflict": sum(not r["gt"] and not r["pred"] for r in v),
            }
        )
        if tag == "all":
            continue
        for k in ("placement", "reverse"):
            s = [r["baselines"][k] for r in v]
            baseline.append(
                {
                    "support": tag,
                    "method": k,
                    "n": n,
                    "seams": sum(r["seams"] for r in v),
                    "original_bad": sum(r["bad"] for r in v),
                    "wrong": sum(r["bad"] > 0 for r in v),
                    "flagged": sum(not r["pred"] and r["bad"] > 0 for r in v),
                    "false": sum(not r["pred"] and not r["bad"] for r in v),
                    "gauge": sum(r["consistent"] and r["bad"] > 0 for r in v),
                    "flipped_panels": sum(r["reorient"] or 0 for r in v),
                    "missing": sum(r["missing"] for r in v) if k == "placement" else 0,
                    "after_wrong": sum(x["bad"] > 0 for x in s),
                    **{
                        key: sum(t[key] for t in s)
                        for key in ("bad", "corrected", "introduced")
                    },
                }
            )
    cases = [r["mesh"] for r in rows if "mesh" in r]
    ok = [r for r in cases if "error" not in r]
    if len(cases) != 3:
        raise ValueError("Missing reversal case")
    pairs = [t for r in ok for t in r["affected"]]
    mesh = {
        "n": len(cases),
        "valid": len(ok),
        "seams": len(pairs),
        **{k: sum(r[k] for r in ok) for k in ("vertices", "triangles", "all_nodes")},
        **{k: sum(t[k] for t in pairs) for k in ("nodes", "changed", "ends")},
    }
    return {
        "seam_parity.csv": checks,
        "seam_flip_controls.csv": baseline,
        "seam_mesh_change.csv": [mesh],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in SOURCES}
    parent = src["sewn_map_audit"][0]
    if not (
        h["sewn_map_audit"] == LOCK
        and h["stronger"] == RECEIPTS["stronger"]
        and all(h[k] == v for k, v in parent["sources"].items())
        and digest(paired / "paired.json") == src["contour_covariance"][0]["paired"]
    ):
        raise ValueError("Changed receipts")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "sources": h,
        "helpers": {**parent["helpers"], **signature(SOURCES.values())},
        "modules": {
            k: digest(Path(k))
            for k in ("sewable/core/pattern.py", "sewable/pipeline/mesh.py")
        },
    }
    out = root / "seam_parity"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        data = tables([checked(out, f, i) for i in range(1, 501)])
        if old != meta or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different results")
        print("Verified orientation and mesh audit")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append({"rank": i, "input": sig, **evaluate(items, sig, truth[i - 1])})
    seal(out, meta, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

"""Factor boundary errors by controlled swaps under full signed contour isomorphism."""

import argparse
import json
from pathlib import Path

import numpy as np
from guard_cut_geometry import failures
from match_witness import assign, components
from score_stitch_program import parse_output, reference
from solve_local_seam_graph import residual

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import novel_closure as src
from experiments.structure import sewn_mapping as geom
from sewable.core.geometry import Arc
from sewable.eval import metrics
from sewable.gen.stitch_program import compact

SPEC = Path("docs/boundary-swaps.md")
STUDY = "boundary_swaps"
ARCHIVES = {
    "audit_vector_correspondence": old.ARCHIVES["audit_vector_correspondence"],
    "draw": model.ARCHIVES["draw"],
    model.STUDY: "870fb26dc0bdf98946e5605e98c5e997c003d5bf98246405da06bdcdae683cc9",
    model.STUDY + "/drawings": src.DRAW,
}
MODES = ("raw", "size", "turn", "both", "span", "heading", "corners", "shape", "copy")
ARMS = ("image", "totals", "profile")


def points(panel):
    if geom.cycle(panel) != list(range(len(panel.edges))):
        raise ValueError("Unexpected edge order")
    return np.array([e.pts[0] for e in panel.edges])


def centered(p):
    result = {}
    for k, pan in p.panels.items():
        x = points(pan)
        for j, v in enumerate(x - x.mean(0)):
            result[k, j] = v
    return result


def witness(p, g, left, right):
    x, y = centered(p), centered(g)
    a, b = components(left), components(right)
    if {k: len(z) for k, z in a.items()} != {k: len(z) for k, z in b.items()}:
        raise ValueError("No exact contour witness")
    table = {}
    for k in sorted(a):
        opts = []
        for group in a[k]:
            u = group[0]

            def cost(v, u=u):
                return sum(
                    float(np.square(x[i] - y[j]).sum())
                    for i, j in zip(u, v, strict=True)
                )

            opts.append([min((cost(v), v) for v in dest) for dest in b[k]])
        mat = np.array([[z[0] for z in row] for row in opts])
        for i, j in assign(mat):
            table.update(zip(a[k][i][0], opts[i][j][1], strict=True))
    if set(table) != set(x) or set(table.values()) != set(y):
        raise ValueError("Broken map")
    return table


def chords(x):
    return np.roll(x, -1, axis=0) - x


def replace(x, y, mode):
    if mode in ("corners", "copy"):
        return y.copy()
    if mode in ("raw", "shape"):
        return x.copy()
    center = x.mean(0)
    a, b = x - center, y - y.mean(0)
    if mode in ("size", "turn", "both"):
        if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-8:
            return None
        rot = np.eye(2)
        if mode != "size":
            u, _, v = np.linalg.svd(a.T @ b)
            rot = u @ np.diag([1.0, np.sign(np.linalg.det(u @ v))]) @ v
        scale = 1.0 if mode == "turn" else np.linalg.norm(b) / np.linalg.norm(a)
        return center + scale * a @ rot
    if mode not in ("span", "heading"):
        raise ValueError(mode)
    d, e = chords(x), chords(y)
    if mode == "heading":
        d, e = e, d
    norm = np.linalg.norm(d, axis=1, keepdims=True)
    if norm.min() < 1e-7:
        return None
    v = d * np.linalg.norm(e, axis=1, keepdims=True) / norm
    v -= v.mean(0)
    z = np.cumsum(np.vstack((np.zeros(2), v[:-1])), axis=0)
    return center + z - z.mean(0)


def carry(edge, a, b):
    c = edge.copy()
    u = edge.pts[-1] - edge.pts[0]
    v = b - a
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 1e-7:
        return None
    z = complex(*v) / complex(*u)
    m = np.array([[z.real, z.imag], [-z.imag, z.real]])
    c.pts = [a + (pt - edge.pts[0]) @ m for pt in edge.pts]
    c.pts[0], c.pts[-1] = a.copy(), b.copy()
    if isinstance(c, Arc):
        c.radius = edge.radius * abs(z)
    return c


def transform(p, g, table, mode):
    if mode == "raw":
        return p
    q = p.copy()
    for k, pan in q.panels.items():
        x = points(pan)
        dest = [g.edge(table[k, j]) for j in range(len(x))]
        y = np.array([e.pts[0] for e in dest])
        z = replace(x, y, mode)
        if z is None or not np.isfinite(z).all():
            return None
        for j, (s, t) in enumerate(pan.endpoints):
            if np.linalg.norm(dest[j].pts[-1] - y[(j + 1) % len(x)]) > 1e-6:
                raise ValueError("Wrong successor")
            pan.vertices[s] = z[j]
            a, b = z[j], z[(j + 1) % len(x)]
            source = dest[j] if mode in ("shape", "copy") else pan.edges[j]
            e = source.copy() if mode == "copy" else carry(source, a, b)
            if e is None:
                return None
            pan.edges[j] = e
        pan.sync_edges()
    return q


FIELDS = (
    "valid",
    "complete",
    "signed",
    "cut_fail",
    "ready",
    "panel_swaps",
    "wrong_slots",
    "seams",
    "miss",
    "f1_ppm",
    "chamfer_um",
)


def measure(q, g, commands, table):
    if q is None:
        return dict.fromkeys(FIELDS, 0)
    m = metrics.match_panels(q, g)["pairs"]
    panels = {a: b for a, b, _ in m}
    d = {
        (a, u): (b, v)
        for a, b, _ in m
        for u, v in metrics.match_edges(q.panels[a], g.panels[b]).items()
    }
    x, y = geom.system(q), geom.system(g)
    mate, peer = x[2], y[2]
    used = {u: v for u, v in d.items() if u in mate and v in peer}
    hits = sum(
        u < v and u in used and v in used and peer[used[u]][0] == used[v]
        for u, (v, _) in mate.items()
    )
    n = len(q.stitches)
    signed = int(geom.signed(x, y, panels, used))
    cut = int(bool(failures(q)))
    ready = 0
    if signed:
        if hits != n:
            raise ValueError("Incomplete signed map")
        _, _, ops = model.match.transfer(
            q, g, commands, {"mapping": sorted(used.items())}
        )
        ready = int(not cut and all(residual(q, o) <= 3 for o in ops))
    return {
        "valid": 1,
        "complete": int(hits == n),
        "signed": signed,
        "cut_fail": cut,
        "ready": ready,
        "panel_swaps": sum(panels[k] != table[k, 0][0] for k in panels),
        "wrong_slots": sum(d.get(k) != v for k, v in table.items()),
        "seams": n,
        "miss": n - hits,
        "f1_ppm": round(1e6 * hits / n),
        "chamfer_um": round(1000 * sum(c for _, _, c in m) / len(m)),
    }


def inspect(obj, ref, complete):
    g, commands = reference(ref)
    p = parse_output(compact(obj), "geometry")[0]
    left = old.structure(obj)
    right = old.structure(json.loads(ref["geometry_text"]))
    t = witness(p, g, left, right)
    out = {k: measure(transform(p, g, t, k), g, commands, t) for k in MODES}
    if out["raw"]["complete"] != complete:
        raise ValueError("Wrong raw assignment")
    return {"witness": sorted(t.items()), "scores": out}


def evaluate(items, sig, ref):
    v, b, *extra = items
    if v["novel"] != int(bool(extra)):
        raise ValueError("Wrong novel cohort")
    entry = b["drawings"][b["owners"]["joint"]]["entries"]["separate"]
    result = {}
    cache = {}

    def one(k, e):
        if not e:
            return
        if k == "image":
            z = entry
            bit = v["scores"]["vector"]["complete"]
        else:
            z = raw["entries"][raw["owners"][k]]
            bit = grade["grades"][k]["scores"]["complete"]
        obj = z["drawing"]["geometry"]
        key = compact(obj)
        if key not in cache:
            cache[key] = inspect(obj, ref, bit)
        result[k] = cache[key]
        if result[k]["scores"]["raw"]["complete"] != bit:
            raise ValueError("Shared drawing mismatch")

    one("image", v["levels"]["exact"])
    if extra:
        grade, raw = extra
        if (
            grade["input"] != sig[3]
            or raw["entries"][raw["owners"]["first"]] != entry
            or grade["grades"]["first"]["scores"]["exact"] != v["levels"]["exact"]
        ):
            raise ValueError("Wrong novel parent")
        for k in ARMS[1:]:
            one(k, grade["grades"][k]["scores"]["exact"])
    return {"novel": v["novel"], "results": result}


def tables(rows):
    table = []
    changes = []
    if len(rows) != 500 or sum(r["novel"] for r in rows) != 42:
        raise ValueError("Wrong cohort")
    for group, n in (
        ("all", 177),
        ("miss", 59),
        ("image", 4),
        ("totals", 6),
        ("profile", 9),
    ):
        key = "image" if group in ("all", "miss") else group
        sub = [
            r["results"][key]["scores"]
            for r in rows
            if key in r["results"] and (group in ("all", "miss") or r["novel"])
        ]
        if group == "miss":
            sub = [x for x in sub if not x["raw"]["complete"]]
        if len(sub) != n:
            raise ValueError("Incorrect denominator")
        for k in MODES:
            z = {f: sum(r[k][f] for r in sub) for f in FIELDS}
            z["f1_ppm"] = round(z["f1_ppm"] / n)
            z["chamfer_um"] = round(z["chamfer_um"] / max(1, z["valid"]))
            table.append({"group": group, "mode": k, "n": n, **z})
        for k, m in [(k, "raw") for k in MODES[1:]] + [
            ("heading", "span"),
            ("corners", "both"),
            ("corners", "shape"),
            ("copy", "corners"),
        ]:
            record = {"group": group, "a": k, "b": m}
            for f in ("complete", "signed", "ready"):
                record[f + "_gain"] = sum(r[k][f] > r[m][f] for r in sub)
                record[f + "_loss"] = sum(r[k][f] < r[m][f] for r in sub)
            changes.append(record)
    return {"boundary_swaps.csv": table, "boundary_swaps_pairs.csv": changes}


def run(root, paired, refs, published):
    old.private(root)
    cohort = old.cohort(paired, refs)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "paired": old.digest(paired / "paired.json"),
        "refs": old.digest(refs),
        "metrics": old.digest(Path(metrics.__file__)),
        "geom": old.digest(Path(geom.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    novel = {i for i in range(1, 501) if f"case_{i:03d}.json" in arc[-1][1]}
    if len(novel) != 42:
        raise ValueError("Changed subcohort")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            use = arc if i in novel else arc[:2]
            sig = [f[f"case_{i:03d}.json"] for _, f in use]
            items = [old.checked(path, f, i) for path, f in use]
            z = evaluate(items, sig, cohort[i - 1])
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

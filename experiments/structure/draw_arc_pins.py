"""Retry only initially frozen pins by keeping the sweep of incident arcs."""

import argparse
from pathlib import Path

import locked_edge_response as edit
import numpy as np
from compare_visible_repairs import pair
from solve_local_seam_graph import vertices

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import draw_verified_edits as src
from sewable.core.geometry import Arc
from sewable.solver.solve import _degenerate_edges

SPEC = Path("docs/release-arc-pins.md")
STUDY = "draw_arc_pins"
ARCHIVES = {
    src.STUDY: "e09881a440dc71018c4c927ff538aedc041e1ddef86920e9581b6c7109974fec",
    **src.ARCHIVES,
}


def scale_arcs(p, q, name):
    for e, b in zip(q.panels[name].edges, p.panels[name].edges, strict=True):
        if not isinstance(e, Arc):
            continue
        c, d = b.chord(), e.chord()
        if abs(c - d) < 1e-12:
            continue
        if min(c, d) < 1e-6 or 2 * b.radius + 1e-7 < c:
            return False
        e.radius = b.radius * d / c
        if abs(e.length() - b.length() * d / c) > 1e-4:
            return False
    return True


def slide(p, q, x, t, locked):
    edge = q.edge(x)
    if not isinstance(edge, Arc):
        status = edit.slide(q, x, t, locked)
    elif abs(t - edge.length()) < 1e-8:
        status = "hit"
    else:
        keys = [
            (k[1], sign)
            for k, sign in zip(vertices(q, x), (-1, 1), strict=True)
            if k not in locked
        ]
        if not keys or edge.chord() < 1e-6:
            return "fixed"
        v = (edge.pts[1] - edge.pts[0]) * (t / edge.length() - 1) / len(keys)
        fraction = min(1.0, 10.0 / max(1e-12, np.abs(v).sum()))
        for i, s in keys:
            q.panels[x[0]].vertices[i] += s * fraction * v
        q.panels[x[0]].sync_edges()
        status = "hit" if fraction == 1.0 else "limited"
    if not scale_arcs(p, q, x[0]) or _degenerate_edges(q, edit.MIN, p):
        return "degenerate"
    if status == "hit" and abs(q.edge(x).length() - t) > 0.001:
        raise ValueError("Wrong length")
    return status


def retry(p, a, b, d, ops):
    x, y = p.edge(a).length(), p.edge(b).length()
    q = p.copy()
    s = slide(p, q, a, x + d, set())
    if s != "hit":
        return {"status": s}
    pins = set(vertices(p, a))
    xnew = q.edge(a).length()
    partner = q.edge(b).length()
    targets = {
        "hold": partner,
        "equal": xnew,
        "ratio": xnew * y / x,
        **{k: edit.response(v, a, xnew, partner) for k, v in ops.items()},
    }
    results = {}
    for k, t in targets.items():
        r = q.copy()
        st = slide(p, r, b, t, pins)
        if abs(r.edge(a).length() - xnew) > 1e-6:
            raise ValueError("Pin moved")
        results[k] = {"status": st}
        if st != "degenerate":
            results[k].update(
                target=t, moves=edit.delta(p, r, pins | set(vertices(p, b)))
            )
    return {"status": "hit", "results": results}


def evaluate(items, sig):
    draw = items[0]
    if draw["input"] != sig[1:]:
        raise ValueError("Changed source")
    arm, info = src.parent(items[1:], sig[1:])
    if arm != draw["arm"]:
        raise ValueError("Different drawing")
    retries = []
    for i, t in enumerate(draw["trials"]):
        p = info[1]
        key = pair(*t["pair"])
        for j, z in enumerate(t["edits"]):
            if z["status"] == "hit":
                continue
            a, b = key if j < 2 else key[::-1]
            if z["status"] != "fixed" or not set(vertices(p, a)) <= edit.freeze(p):
                raise ValueError("Wrong obstruction")
            r = retry(p, a, b, edit.STEP[j % 2], t["ops"])
            retries.append({"i": i, "j": j, "edge": p.edge(a).kind, "response": r})
    return {"arm": arm, "retries": retries}


def tables(rows):
    table = []
    for arm, n in (("keep", 588), ("soft", 36)):
        sub = [z for r in rows if r["arm"] == arm for z in r["retries"]]
        if len(sub) != n:
            raise ValueError("Missing blocks")
        for k in sorted({r["edge"] for r in sub}):
            group = [r for r in sub if r["edge"] == k]
            table.append(
                {
                    "arm": arm,
                    "edge": k,
                    "blocks": len(group),
                    "pinned": sum(r["response"]["status"] == "hit" for r in group),
                }
            )
    return {"arc_pin_inputs.csv": table}


def run(root, published):
    old.private(root)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "editor": old.digest(Path(edit.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(path, f, i) for path, f in arc]
            z = evaluate(items, sig)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

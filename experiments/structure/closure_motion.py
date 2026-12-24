"""Trace the movement centers and fixed-panel shape changes of S145."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from score_stitch_program import parse_output, reference
from summarize_visual_mates import interval

from experiments.structure import audit_novel_counts as old
from experiments.structure import closure_timing as src
from experiments.structure import draw_novel_counts as model
from sewable.eval import metrics
from sewable.gen.stitch_program import compact

SPEC = Path("docs/closure-motion.md")
STUDY = "closure_motion"
ARCHIVES = {
    src.STUDY: "564448a33ddd1559bd785abc364a988fac40732fd533a6b8433217234ec77b30",
    "boundary_swaps": src.ARCHIVES["boundary_swaps"],
    "draw": src.ARCHIVES["draw"],
}
LIMIT = 10.00001
MEASURES = ("iou", "chamfer")
DIST = ("center", "local", "total")


def peak(a, b):
    if set(a.panels) != set(b.panels):
        raise ValueError("Changed panels")
    high = 0.0
    for name, v in a.panels.items():
        w = b.panels[name]
        if v.endpoints != w.endpoints or v.vertices.shape != w.vertices.shape:
            raise ValueError("Changed slots")
        delta = np.abs(v.vertices - w.vertices).sum(1)
        if not np.isfinite(delta).all():
            raise ValueError("Non-finite movement")
        high = max(high, float(delta.max()))
    return high


def fidelity(p, ref, panels):
    if (
        len(ref) != len(panels)
        or set(panels) != set(p.panels)
        or set(panels.values()) != set(ref)
    ):
        raise ValueError("Expected bijection")
    iou = []
    cd = []
    for a in metrics._geoms(p, 2.0, "centroid"):
        b = ref[panels[a.name]]
        iou.append(metrics.polygon_iou(a.poly, b.poly))
        cd.append(metrics.chamfer_2d(a.samples, b.samples))
    if not np.isfinite(iou + cd).all():
        raise ValueError("Invalid fidelity")
    return {"iou": float(np.mean(iou)), "chamfer": float(np.mean(cd))}


def inspect(anchor, d, solution, ref, panels):
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    q = model.match.restore(p, **solution["step"])
    dist = {"center": peak(p, anchor), "local": peak(q, p), "total": peak(q, anchor)}
    if dist["local"] > LIMIT or dist["total"] > dist["local"] + dist["center"] + 1e-6:
        raise ValueError("Unexpected motion")
    return {**dist, **fidelity(q, ref, panels)}


def evaluate(items, sig, ref):
    row, swap, b = items
    if row["input"][1:3] != sig[1:]:
        raise ValueError("Parent drift")
    if not row["eligible"]:
        return {"eligible": 0}
    table = swap["results"]["image"]["witness"]
    panels = {a[0]: b[0] for a, b in table}
    if any(panels[a[0]] != b[0] for a, b in table):
        raise ValueError("Panel split")
    target = {g.name: g for g in metrics._geoms(reference(ref)[0], 2.0, "centroid")}
    base = b["drawings"][b["owners"]["joint"]]["entries"]["separate"]
    anchor = parse_output(compact(base["drawing"]["geometry"]), "geometry")[0]
    results = {}
    cached = {}
    for k in src.ARMS:
        e = src.entry(row, k)
        solution = base["solution"] if k == "baseline" else e["solution"]
        valid = int(e["drawing"]["status"] == "ok" and solution["status"] == "ok")
        z = {
            "ready": e.get("solved", {}).get("ready", 0),
            "valid": valid,
            "barrier": e["barrier"],
            "status": solution["status"],
        }
        if valid:
            key = compact([e["drawing"], solution])
            if key not in cached:
                cached[key] = inspect(anchor, e["drawing"], solution, target, panels)
            z.update(cached[key])
        if k in ("baseline", "late") and (not valid or z["center"] > 1e-6):
            raise ValueError("Wrong anchor")
        results[k] = z
    return {**{k: row[k] for k in ("eligible", "miss", "image")}, "results": results}


def contrasts(sub, a, b, head):
    pairs = [(r[a], r[b]) for r in sub if r[a]["valid"] and r[b]["valid"]]
    d = np.array([[x[k] - y[k] for k in MEASURES] for x, y in pairs])
    ci = interval(d) if len(d) >= 10 else None
    rec = {**head, "a": a, "b": b, "common": len(d)}
    for j, k in enumerate(MEASURES):
        rec.update(
            {
                k + "_micro": round(1e6 * d[:, j].mean()),
                k + "_low": ci[j, 1] if ci is not None else "na",
                k + "_high": ci[j, 2] if ci is not None else "na",
            }
        )
    gain = [(r[a], r[b]) for r in sub if r[a]["ready"] > r[b]["ready"]]
    old_barrier = Counter(y["barrier"] for x, y in gain)
    return {
        **rec,
        "gains": len(gain),
        "losses": sum(r[a]["ready"] < r[b]["ready"] for r in sub),
        "center_over": sum(x["center"] > LIMIT for x, y in gain),
        "total_over": sum(x["total"] > LIMIT for x, y in gain),
        "iou_worse": sum(y["valid"] and x["iou"] < y["iou"] for x, y in gain),
        "iou_better": sum(y["valid"] and x["iou"] > y["iou"] for x, y in gain),
        **{k: old_barrier[k] for k in (*src.BARRIERS, "invalid")},
    }


def tables(rows):
    totals = []
    changes = []
    for group, n in (("eligible", 177), ("miss", 59), ("image", 4)):
        sub = [r["results"] for r in rows if r.get(group)]
        if len(sub) != n:
            raise ValueError("Wrong denominator")
        head = {"group": group, "n": n}
        for k in src.ARMS:
            valid = [z[k] for z in sub if z[k]["valid"]]
            rec = {
                **head,
                "arm": k,
                "valid": len(valid),
                "invalid": sum(z[k]["barrier"] == "invalid" for z in sub),
                "failed": sum(z[k]["status"] == "solver_failed" for z in sub),
                "ready": sum(z["ready"] for z in valid),
            }
            for m in (*DIST, *MEASURES):
                rec[m + "_micro"] = round(1e6 * np.mean([z[m] for z in valid]))
            for m in DIST:
                rec[m + "_over"] = sum(z[m] > LIMIT for z in valid)
            totals.append(rec)
        for a, b in (
            *zip(src.ARMS[1:], src.ARMS[:-1], strict=True),
            ("full", "late"),
            ("full", "baseline"),
        ):
            changes.append(contrasts(sub, a, b, head))
    return {"closure_motion.csv": totals, "closure_motion_pairs.csv": changes}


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
        "source": old.digest(Path(src.__file__)),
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

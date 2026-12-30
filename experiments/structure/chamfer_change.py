"""Separate outline motion, area-centroid drift and rematching in S349."""

import argparse
from pathlib import Path

import numpy as np
from free_boundary_lengths import restore
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from experiments.structure import grade_joint_conditions as prior
from sewable.eval import metrics
from sewable.gen.stitch_program import compact

SPEC = Path("docs/chamfer-change.md")
STUDY = "chamfer_change"
store = prior.store
ARCHIVES = {
    prior.STUDY: "e4f3fa5fbf7a2e5e63d88b0c294e96524567983bb18e84f693a29ce9c3455956",
    prior.draw.STUDY: "457704a57b6126a61ff4b6a484aabac05c933ad8ecd9ddaa97042c6aa2f66901",
}


def frame(poly, c):
    lo, hi = poly.min(0), poly.max(0)
    x, y = poly.T
    area = abs(float((x * np.roll(y, -1) - y * np.roll(x, -1)).sum())) / 2
    offset = np.maximum(0, np.maximum(lo - c, c - hi))
    return float(np.linalg.norm(offset)), area / max(1e-12, float(np.prod(hi - lo)))


def detail(entry, target, before, after):
    obj = entry["drawing"]["geometry"]
    raw = parse_output(compact(obj), "geometry")[0]
    final = restore(raw, **entry["solutions"]["a"]["step"])
    u, v, w = [metrics._geoms(z, 2.0, "centroid") for z in (raw, final, target)]
    a, b, gt = [{p.name: p for p in seq} for seq in (u, v, w)]
    first = metrics._match_geoms(u, w, None)["pairs"]
    last = metrics._match_geoms(v, w, None)["pairs"]

    def avg(data):
        return round(1000 * float(np.mean(data)))

    if before != avg([p[2] for p in first]) or after != avg([p[2] for p in last]):
        raise ValueError("Distance drift")
    frozen = avg(
        [
            metrics.chamfer_2d(
                b[x].samples + (b[x].centroid - a[x].centroid), gt[y].samples
            )
            for x, y, _ in first
        ]
    )
    centered = avg(
        [metrics.chamfer_2d(b[x].samples, gt[y].samples) for x, y, _ in first]
    )
    if after > centered:
        raise ValueError("Suboptimal rematching")
    vertex = prior.prior.audit.displacement(raw, final)
    if vertex > 10.00001:
        raise ValueError("Movement cap exceeded")
    curve = max(
        float(abs(e.point(t) - f.point(t)).sum())
        for k, p in raw.panels.items()
        for e, f in zip(p.edges, final.panels[k].edges, strict=True)
        for t in np.linspace(0, 1, 65)
    )
    worst = max(a, key=lambda k: np.linalg.norm(a[k].centroid - b[k].centroid))
    x, y = a[worst], b[worst]
    delta = float(np.linalg.norm(x.centroid - y.centroid))
    outside, ratio = frame(y.poly + y.centroid, y.centroid)
    return {
        "frame_um": frozen - before,
        "centering_um": centered - frozen,
        "rematch_um": after - centered,
        "vertex_um": round(1000 * vertex),
        "sample_um": round(1000 * curve),
        "center_um": round(1000 * delta),
        "outside_um": round(1000 * outside),
        "area_ppm": round(1e6 * ratio),
        "cut": int(bool(prior.prior.audit.failures(final))),
    }


def differences(row):
    return {
        k: [row["scores"][k][s]["cd_um"] for s in ("raw", "final")]
        for k in ("aa", "ma")
    }


def assess(items, sig, ref):
    row, pred = items
    if row["input"][prior.draw.STUDY] != sig[prior.draw.STUDY]:
        raise ValueError("Changed inputs")
    out = {}
    for k, (a, b) in differences(row).items():
        r = {"before": a, "after": b, "change": b - a}
        if abs(a - b) > 10000:
            entry = pred["entries"]["a" if pred["same"] else k[0]]
            r["tail"] = detail(entry, reference(ref)[0], a, b)
            if r["tail"]["cut"] != row["scores"][k]["final"]["t1_fail"]:
                raise ValueError("Cut drift")
        out[k] = r
    return {"novel": row["novel"], "scores": out}


def tables(rows):
    result = []
    for g, n in (("all", 500), ("novel", 42)):
        for k in ("aa", "ma"):
            group = [r["scores"][k] for r in rows if g == "all" or r[g]]
            if len(group) != n:
                raise ValueError("Population drift")
            tail = [r["tail"] for r in group if "tail" in r]
            result.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    "tail": len(tail),
                    **{
                        m: sum(r[m] for r in group)
                        for m in ("before", "after", "change")
                    },
                    "tail_change": sum(r["change"] for r in group if "tail" in r),
                    **{
                        m: sum(r[m] for r in tail)
                        for m in ("frame_um", "centering_um", "rematch_um", "cut")
                    },
                    **{
                        m: max((r[m] for r in tail), default=0)
                        for m in ("vertex_um", "sample_um", "center_um", "outside_um")
                    },
                    "min_area_ppm": min((r["area_ppm"] for r in tail), default=0),
                }
            )
    return {"projection_chamfer_change.csv": result}


def run(root, paired, refs, full, published):
    cfg = read(root / prior.STUDY / "protocol.json")
    if cfg["paired"] != digest(paired / "paired.json") or cfg["refs"] != digest(refs):
        raise ValueError("Changed population")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "modules": [digest(Path(m.__file__)) for m in (store, metrics, prior)],
        "helpers": signature(
            (
                "free_boundary_lengths",
                "score_stitch_program",
                "score_coupled_images",
                "guard_cut_geometry",
            )
        ),
    }
    pop = store.old.cohort(paired, refs)
    path = root / STUDY
    if not full:
        indices = {k: store.old.bind(root / k, h) for k, h in ARCHIVES.items()}
        for i in range(1, 501):
            earlier = store.old.checked(root / prior.STUDY, indices[prior.STUDY], i)
            if any(abs(a - b) > 10000 for a, b in differences(earlier).values()):
                items = [store.old.checked(root / k, v, i) for k, v in indices.items()]
                sig = {k: v[f"case_{i:03d}.json"] for k, v in indices.items()}
                probe = {
                    "rank": i,
                    "input": sig,
                    "output": assess(items, sig, pop[i - 1]),
                }
                if not published:
                    path.mkdir(exist_ok=True)
                    record_json(path / "probe.json", probe)
                if probe != read(path / "probe.json"):
                    raise ValueError("Probe mismatch")
                break
    if full:
        store.old.base.check(path, "first")
    probe = read(path / "probe.json")
    tag["probe"] = digest(path / "probe.json")

    def evaluate(i, items, sig):
        z = assess(items, sig, pop[i - 1])
        if i == probe["rank"] and (z != probe["output"] or sig != probe["input"]):
            raise ValueError("Eligible pilot drift")
        return z

    store.stage(root, STUDY, tag, full, published, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

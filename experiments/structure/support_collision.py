"""Test reference outline separation among old panel assignment disagreements."""

import argparse
from pathlib import Path

import numpy as np
import torch
from score_stitch_program import reference

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import support_coverage as src
from experiments.structure import train_panel_extent as train
from sewable.eval import metrics

SPEC = Path("docs/support-collision.md")
STUDY = "support_collision"
ARCHIVES = {
    src.STUDY: "4e80fc9def9fa1d6b5e7bbec1ed6ac1442bb5c4932deaca4a86193aea24c14b5"
}


def directed(samples, poly):
    edge = np.roll(poly, -1, axis=0) - poly
    den = np.square(edge).sum(1)
    den[den == 0] = 1
    total = 0.0
    for start in range(0, len(samples), 128):
        offset = samples[start : start + 128, None, :] - poly[None, :, :]
        t = (np.einsum("ijk,jk->ij", offset, edge) / den).clip(0, 1)
        total += np.sqrt(np.square(offset - t[:, :, None] * edge).sum(2).min(1)).sum()
    return float(total / len(samples))


def compare(a, b):
    dense = [metrics.resample_closed(p, 1.0) for p in (a, b)]
    d = (directed(dense[0], b) + directed(dense[1], a)) / 2
    c = metrics.chamfer_2d(
        metrics.resample_closed(a, 2.0), metrics.resample_closed(b, 2.0)
    )
    v = torch.as_tensor(np.concatenate([a, b]), dtype=torch.float64)
    idx = torch.arange(len(v)).ge(len(a)).long()
    f, g = train.supports(v, idx, 2)
    e = float((f - g).square().mean().sqrt())
    if not np.isfinite([d, c, e]).all():
        raise ValueError("Invalid distance")
    return {"segment": d, "chamfer": c, "support": e}


def evaluate(items, sig, ref, pilot):
    (r,) = items
    if not r.get("positive"):
        return {"positive": 0}
    gt = reference(ref)[0]
    names = list(gt.panels)
    h, adj = src.describe(gt, names)
    different = train.conflicts(adj)
    pairs = sorted(
        {tuple(sorted((i, j))) for i, j in enumerate(r["permutation"]) if i != j}
    )
    shapes = []
    for panel in gt.panels.values():
        p = panel.outline(0.1)
        if not np.array_equal(p, metrics.panel_outline(panel)):
            raise ValueError("Different geometry")
        shapes.append(p - metrics.polygon_centroid(p))
    records = []
    for i, j in pairs:
        if not different[i, j]:
            raise ValueError("Unexpected transposition symmetry")
        gap = (h[i] - h[j]).square().mean().sqrt()
        z = compare(shapes[i], shapes[j])
        if pilot and z != compare(shapes[j], shapes[i]):
            raise ValueError("Asymmetric comparison")
        records.append({"pair": [i, j], "collision": int(gap < 0.001), **z})
    if (
        len(records) != r["counts"]["links"]
        or sum(z["collision"] for z in records) != r["counts"]["identical"]
    ):
        raise ValueError("Different link membership")
    return {"positive": 1, "links": records}


def flags(z):
    d = z["segment"]
    c = z["chamfer"]
    e = z["support"]
    return {
        "total": True,
        "support_large": e > 1,
        "segment_large": d > 1,
        "outline_only": d > 1 and e <= 1,
        "small": 1e-6 < d <= 1,
        "negligible": d <= 1e-6,
        "chamfer_large": c > 1,
        "chamfer_visible": c > 0.1,
        "phase": c > 0.1 and d <= 1e-6,
    }


def tables(rows):
    result = []
    cases = [r for r in rows if r["positive"]]
    if len(cases) != 58:
        raise ValueError("Unexpected designs")
    for name, bit, n in (("collision", 1, 57), ("other", 0, 112)):
        designs = [
            [flags(z) for z in r["links"] if z["collision"] == bit] for r in cases
        ]
        flat = [v for g in designs for v in g]
        if len(flat) != n:
            raise ValueError("Unexpected links")
        for unit, groups in (("links", [[v] for v in flat]), ("designs", designs)):
            result.append(
                {
                    "group": name,
                    "unit": unit,
                    **{k: sum(any(z[k] for z in g) for g in groups) for k in flat[0]},
                }
            )
    return {"support_collision.csv": result}


def run(root, paired, refs, published, full):
    torch.set_num_threads(1)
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
        "match": old.digest(Path(model.match.__file__)),
        "metrics": old.digest(Path(metrics.__file__)),
        "selector": old.digest(Path(train.__file__)),
        "assignment": old.digest(Path(src.__file__)),
        "source": old.digest(Path(src.src.__file__)),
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
            z = evaluate(items, sig, cohort[i - 1], i <= 8)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)
        if n == 8 and not published and not full:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    p.add_argument("--full", action="store_true")
    run(**vars(p.parse_args()))

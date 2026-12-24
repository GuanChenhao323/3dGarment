"""Blindly test whether a projected panel still recognizes its raw outline."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import paired8_transfer as base
from paired_endpoint import PLAN, cohort, locked
from predict_stitch_program import collect, digest, read, record_json
from scipy.optimize import linear_sum_assignment

from experiments.structure import draw_novel_counts as writer
from sewable.eval import metrics

STUDY = "blind_panel_retention"
SPEC = Path("docs/blind-panel-retention.md")
ARMS = {"geometry": "procedure", "program": "emitted"}
MODES = ("assignment", "nearest", "own")
EPS = 1e-6


def cost(p, q):
    a, b = (metrics._geoms(x, 2.0, "centroid") for x in (q, p))
    if [x.name for x in a] != [y.name for y in b]:
        raise ValueError("Panel identities changed")
    return np.array([[metrics.chamfer_2d(x.samples, y.samples) for y in b] for x in a])


def decide(c, ok):
    if (
        c.ndim != 2
        or c.shape[0] != c.shape[1]
        or not len(c)
        or not np.isfinite(c).all()
    ):
        raise ValueError("Need a finite square matrix")
    rows, cols = linear_sum_assignment(c)
    margin = float(c.trace() - c[rows, cols].sum())
    nearest = float(np.max(c.diagonal() - c.min(1)))
    if margin < -EPS or nearest < -EPS:
        raise ValueError("Invalid optimum")
    return {
        "assignment": int(margin > EPS),
        "nearest": int(nearest > EPS),
        "own": int(not ok),
        "margin": margin,
        "row_margin": nearest,
        "permutation": cols.tolist(),
    }


def apply(text, arm, item):
    if "invalid" in item:
        return None
    p = base.parse_output(text, arm)[0]
    q, ops = base.reconstruct(p, item["variants"], ARMS[arm])
    if not ops:
        raise ValueError("Missing operations")
    raw, post = (int(all(base.residual(z, o) <= 3 for o in ops)) for z in (p, q))
    c = cost(p, q)
    return {
        **decide(c, post),
        "cost": c.tolist(),
        "raw_ok": raw,
        "post_ok": post,
        "motion": float(base.displacement(p, q)),
    }


def run(val, adr, root, published):
    base.private(root)
    seal = locked(val / "graded.json", base.DEVELOPMENT)
    plan = locked(val / "plan.json", PLAN)
    data = locked(val / "inputs.json", plan["inputs"])
    cohort(data, "val", 500)
    proof = locked(val / "grade/protocol.json", seal["protocol"])
    texts = {}
    for j, k in enumerate(ARMS):
        spec, t = collect(val, k, data)
        if (
            spec != proof[k]
            or sha256(base.compact(t).encode()).hexdigest() != proof["texts"][j]
        ):
            raise ValueError("Wrong generator")
        texts[k] = t
    draw = adr / "inputs/generated"
    script, h = base.SOURCES["draw8"]
    if digest(draw / "all/done.json") != h:
        raise ValueError("Different projection")
    _, idx = base.inputs(draw, "all", script)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "draw": h,
        "validation": base.DEVELOPMENT,
        "matcher": digest(Path(metrics.__file__)),
        "helpers": base.signature(
            (
                "paired8_transfer",
                "paired_endpoint",
                "predict_stitch_program",
                "grade_stitch_addresses",
                "solve_local_seam_graph",
                "score_stitch_program",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed experiment")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            r = base.archive(draw, idx, i)
            if r["design"] != data["cases"][i - 1]["design_id"]:
                raise ValueError("Wrong input")
            arms = {k: apply(texts[k][i - 1], k, r["drawings"][k]) for k in ARMS}
            rows.append({"rank": i, "input": idx[f"case_{i:03d}.json"], "arms": arms})
            if i % 50 == 0:
                print(i, flush=True)
        writer.save(out, part, rows, published)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))

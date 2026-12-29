"""Replay Height topology grades, then compare contact and run invariants."""

import argparse
import json
from pathlib import Path

from audit_sewn_order import levels
from predict_stitch_program import digest, read
from seam_fragments import signature
from stitch_topology import contour_key, structure

from experiments.structure import novel_realization as src
from experiments.structure import seam_subdivision as runs

STUDY = "seam_subdivision"
SPEC = Path("docs/seam-subdivision.md")
ARCHIVES = {
    src.draw.STUDY: "cecc8831618358226f25a155282b5792ca4347045bb835f897cb9e4bf1a2d453",
    **src.ARCHIVES,
}


def evaluate(items, sig, ref):
    draw, hist = items
    if hist["input"][src.draw.STUDY] != sig[src.draw.STUDY]:
        raise ValueError("Mismatch")
    drawing = draw["drawings"][draw["owners"]["coupled_image"]]["drawing"]
    a = structure(drawing["geometry"])
    b = structure(json.loads(ref["geometry_text"]))
    score = hist["scores"]["coupled_image"]["final"]
    if drawing["status"] != "ok" or score["generation_rejected"]:
        raise ValueError("Missing drawing")
    grades = levels(a, b)
    if grades["exact"] != hist["exact"]:
        raise ValueError("Contour changed")
    check = runs.compare(a, b, contour_key)
    if (
        grades["collapsed"] > check["signed_runs"]
        or grades["incidence"] > check["contact"]
    ):
        raise ValueError("Failed a necessary condition")
    return {
        **grades,
        **check,
        **{k: int(hist[k]) for k in ("unseen", "novel")},
        "panels": int(len(a[0]) == len(b[0])),
        "stitches": int(len(a[1]) == len(b[1])),
        "pred": len(a[1]),
        "target": len(b[1]),
        **{k: score[k] for k in ("complete", "t1_fail", "joint")},
    }


FIELDS = (
    "panels",
    "stitches",
    "pred",
    "target",
    "incidence",
    "oriented",
    "exact",
    "collapsed",
    "contact",
    "run_graph",
    "signed_runs",
    "pred_runs",
    "target_runs",
    "complete",
    "t1_fail",
    "joint",
)


def tables(rows):
    out = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Wrong population")
        for bucket, sub in [
            ("total", seq),
            ("same", [r for r in seq if r["stitches"]]),
            ("panels_only", [r for r in seq if r["panels"] and not r["stitches"]]),
            ("neither", [r for r in seq if not r["panels"] and not r["stitches"]]),
        ]:
            out.append(
                {
                    "group": group,
                    "bucket": bucket,
                    "n": len(sub),
                    **{k: sum(r[k] for r in sub) for k in FIELDS},
                }
            )
    return {"seam_subdivision.csv": out}


def run(root, paired, refs, full, published):
    cfg = read(root / src.grade.STUDY / "protocol.json")
    if cfg["refs"] != digest(refs) or cfg["paired"] != digest(paired / "paired.json"):
        raise ValueError("Drift")
    tag = {
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "merge": digest(Path(runs.__file__)),
        "helpers": signature(("audit_sewn_order", "stitch_topology")),
    }
    if full:
        src.store.old.base.check(root / STUDY, "first")
    pop = src.store.old.cohort(paired, refs)
    src.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

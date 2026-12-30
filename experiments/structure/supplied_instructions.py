"""Audit directed operations and continuous amounts at immutable supplied-graph addresses."""

import argparse
import json
from pathlib import Path

import audit_ordered_amounts as axis
from predict_stitch_program import digest, read

from experiments.structure import layout_scale_reach as reach
from experiments.structure import supplied_connectivity as src

store = src.store
SPEC = Path("docs/supplied-instructions.md")
STUDY = "supplied_instructions"


def evaluate(row, ref, options, m):
    if not row["novel"]:
        return {"novel": False}
    target = axis.rings(
        axis.annotated(
            axis.structure(json.loads(ref["geometry_text"])),
            truth=axis.expected(*axis.reference(ref)),
        ),
        True,
    )
    out = {}
    for k, v in row["plans"].items():
        earlier = row["results"][k]
        for reader in ("operations", "mode"):
            z = (
                axis.solve(v, reader, target, options, m)
                if earlier["oriented"]
                else [0, 0]
            )
            reach.cause(*z)
            if reader == "operations" and any(
                bool(earlier[f]) != (z[0] >= j)
                for j, f in ((1, "oriented"), (2, "kind"), (3, "donor"), (7, "full"))
            ):
                raise ValueError("Disagrees with the original scorer")
            if reader == "mode" and z[1] != out[k + "_operations"][1]:
                raise ValueError("Reference capacity changed")
            out[k + "_" + reader] = z
    return {"novel": True, "external_new": row["external_new"], "results": out}


def tables(rows):
    summary = []
    for group, n in (("novel", 42), ("external_new", 14)):
        sub = [r["results"] for r in rows if r.get(group)]
        if len(sub) != n:
            raise ValueError("Population drift")
        for key in sorted(sub[0]):
            summary.append(
                {
                    "group": group,
                    "arm": key,
                    "n": n,
                    **{
                        prefix + "_" + field: sum(v[key][s] >= j for v in sub)
                        for s, prefix in enumerate(("selected", "available"))
                        for j, field in enumerate(reach.FIELDS, 1)
                    },
                }
            )
    return {"supplied_instructions.csv": summary}


def run(root, paired, refs, data, receipt, full, published):
    cfg = read(root / src.STUDY / "protocol.json")
    if (
        cfg["refs"] != digest(refs)
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["code"] != digest(Path(src.__file__))
        or cfg["spec"] != digest(src.SPEC)
    ):
        raise ValueError("Source drift")
    m = read(root / "regional_fit/all/done.json")
    options = axis.inventory(m, axis.load_fit(root, data, {"paired": cfg["paired"]}))
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "refs": cfg["refs"],
        "paired": cfg["paired"],
        "archives": {src.STUDY: receipt},
        "axis": digest(root / "axis_fit/full.json"),
        "fit": axis.FIT,
        "modules": [digest(Path(k.__file__)) for k in (reach, src, store)],
        "helpers": cfg["helpers"],
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items[0], pop[i - 1], options, m),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

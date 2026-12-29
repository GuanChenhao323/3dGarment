"""Separate mistaken self contacts from changes to distinct partners."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import grade_subdivision as prior
from experiments.structure import single_contact as edits

src = prior.src
STUDY = "single_contact"
SPEC = Path("docs/single-contact.md")
ARCHIVES = {
    prior.STUDY: "296514ab59a77fb166f9ce3c7362b3cba243196b9adc9ba08fd4b9eba99d2fd2",
    **prior.ARCHIVES,
}


def evaluate(items, sig, ref):
    before, draw, hist = items
    replay = prior.evaluate([draw, hist], sig, ref)
    if before["input"] != {k: sig[k] for k in prior.ARCHIVES} or any(
        before[k] != v for k, v in replay.items()
    ):
        raise ValueError("S284 changed")
    if not before["panels"]:
        full = plain = "roster"
    elif before["contact"]:
        full = plain = "correct"
    else:
        drawing = draw["drawings"][draw["owners"]["coupled_image"]]["drawing"]
        a, b = [
            prior.runs.graph(structure(obj), True)
            for obj in (drawing["geometry"], json.loads(ref["geometry_text"]))
        ]
        full = edits.classify(a, b)
        plain = edits.classify(edits.stripped(a), edits.stripped(b))
        if full == "equal" or (full in edits.ONE and plain == "multiple"):
            raise ValueError("Inconsistent comparison")
    return {**replay, "full": full, "plain": plain}


def tables(rows):
    out = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Population")
        for mode in ("full", "plain"):
            counts = {k: sum(r[mode] == k for r in seq) for k in edits.OUTCOMES}
            if sum(counts.values()) != n:
                raise ValueError("Dropped cases")
            out.append(
                {
                    "group": group,
                    "mode": mode,
                    "n": n,
                    **counts,
                    "one": sum(counts[k] for k in edits.ONE),
                    "joint": sum(r["joint"] for r in seq),
                }
            )
    return {"single_contact.csv": out}


def run(root, paired, refs, full, published):
    cfg = read(root / src.grade.STUDY / "protocol.json")
    if cfg["refs"] != digest(refs) or cfg["paired"] != digest(paired / "paired.json"):
        raise ValueError("Drift")
    tag = {
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "merge": digest(Path(prior.runs.__file__)),
        "edits": digest(Path(edits.__file__)),
        "prior": digest(Path(prior.__file__)),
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

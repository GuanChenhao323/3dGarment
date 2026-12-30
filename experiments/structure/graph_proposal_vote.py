"""Rank existing image plans from agreement of generated structural outputs alone."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read
from score_anonymous_beam import shape
from score_prefix_beam import compare
from seam_fragments import signature

from experiments.structure import draw_boundary_geometry as bridge

store = bridge.store
ARCHIVES = {k: bridge.ARCHIVES[k] for k in ("height_draw", "boundary_energy_plans")}
STUDY = "graph_proposal_vote"
SPEC = Path("docs/graph-proposal-votes.md")
MODELS = ("height", "joint", "marginal", "mean", "reverse")
LEVELS = ("incidence", "oriented", "exact")


def plans(items, sig):
    first, other = items
    if other["input"]["height_draw"] != sig["height_draw"]:
        raise ValueError("Proposal image mismatch")
    return {
        k: (first if k in ("height", "mean", "reverse") else other)["plans"][k]
        for k in MODELS
    }


def select(graphs):
    support = {}
    for k, g in graphs.items():
        if g:
            hits = [compare(h, g) for h in graphs.values() if h is not None]
            support[k] = [sum(r[m] for r in hits) for m in LEVELS]
    return {"votes": support, "pick": max(support, key=support.get, default=None)}


def choose(items, sig):
    return select(
        {
            k: shape(v["actions"]) if v.get("actions") else None
            for k, v in plans(items, sig).items()
        }
    )


def run(root, paired, full, published):
    h = digest(paired / "paired.json")
    if any(read(root / k / "protocol.json")["paired"] != h for k in ARCHIVES):
        raise ValueError("Mismatched plans")
    tag = {
        "archives": ARCHIVES,
        "paired": h,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "modules": [digest(Path(m.__file__)) for m in (store, bridge)],
        "helpers": signature(
            (
                "audit_sewn_order",
                "score_anonymous_beam",
                "score_prefix_beam",
                "stitch_topology",
            )
        ),
    }
    store.stage(
        root, STUDY, tag, full, published, lambda i, items, sig: choose(items, sig)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

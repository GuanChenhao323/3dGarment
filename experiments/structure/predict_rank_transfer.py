"""Freeze joint, vote and single-peer layouts from generated plans only."""

import argparse
from pathlib import Path

from audit_realized_graphs import named
from predict_stitch_program import digest
from seam_fragments import signature

from experiments.structure import draw_supervision as store
from experiments.structure import rank_transfer as rt

STUDY = "rank_transfers"
SPEC = Path("docs/rank-transfer.md")
ARCHIVES = {
    "endpoint_supervision_plans": "8dd008b98189226eb23f6d5e3d085c9c620d22b4f88871712e2b5455cc29b27c",
    "boundary_energy_plans": "5d878c101f8c7cab746a31102ed467d59144d8a4bcd55612f57e21e3586ad776",
}


def inputs(items):
    new, base = items
    if not new["input"] == base["input"]:
        raise ValueError("Unaligned Height inputs")
    return {"joint": base["plans"]["joint"], **new["plans"]}


def generate(i, items, sig):
    plans = inputs(items)
    parsed = {k: rt.ranks(named(p)) for k, p in plans.items()}
    roster = {k: q[0] for k, q in parsed.items()}
    arms = {}
    for k, (masks, links) in parsed.items():
        p = plans[k]
        if not len(links) == len(p["operations"]) == len(p["mode"]) or not links:
            raise ValueError("Missing instructions")
        choices = rt.transfer(k, roster)
        for rows in choices.values():
            rt.render(rows, links)
        if rt.render(choices["source"], links) != named(p):
            raise ValueError("Failed roundtrip")
        # Only store changed masks. Instructions, ranks and directions are
        # immutable and bound by the per-image source hashes.
        arms[k] = {
            v: {a: m for a, m in rows.items() if m != masks[a]}
            for v, rows in choices.items()
        }
    return {"changes": arms}


def run(root, full, published):
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "modules": [digest(Path(m.__file__)) for m in (rt, store)],
        "helpers": signature(("audit_realized_graphs", "score_anonymous_beam")),
    }
    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))

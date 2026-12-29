"""Solve the complete crossing of predicted coordinates and commands within each stream."""

import argparse
from collections import defaultdict
from pathlib import Path

from predict_stitch_program import digest
from seam_fragments import signature

from experiments.structure import predict_cross_reader as blind
from sewable.gen.stitch_program import compact

store = blind.store
STUDY = "layout_exchange"
SPEC = Path("docs/layout-exchange.md")
DRAW = store.prior.STUDY
ARCHIVES = {
    DRAW: blind.ARCHIVES[DRAW],
    blind.spatial.STUDY: blind.ARCHIVES[blind.spatial.STUDY],
}
KEY = "height_predicted"


def entry(row):
    d = row["entries"][row["owners"]["height"]]
    if d["drawing"]["status"] != "ok":
        raise ValueError("Changed frozen population")
    return d


def organize(plans):
    groups = defaultdict(list)
    for i, v in plans.items():
        groups[tuple(v["actions"])].append(i)
    peers = {}
    for group in groups.values():
        if len({compact(plans[i]["stitches"]) for i in group}) != 1:
            raise ValueError("Unequal stitch addresses")
        for i in group:
            peers[i] = sorted(group)
    return peers


def inventory(root):
    k = blind.spatial.STUDY
    ids = store.old.bind(root / k, ARCHIVES[k])
    plans = {
        i: store.old.checked(root / k, ids, i)["plans"]["height"] for i in range(1, 501)
    }
    peers = organize(plans)
    if (
        sum(len(g) - 1 for g in peers.values()) != 1034
        or sum(len(g) > 1 for g in peers.values()) != 214
    ):
        raise ValueError("Incorrect group support")
    return plans, peers


def run(root, full, published):
    plans, peers = inventory(root)

    def execute(i, items, sig):
        row, source = items
        e = entry(row)
        d = e["drawing"]
        if (
            row["input"][blind.spatial.STUDY] != sig[blind.spatial.STUDY]
            or source["plans"]["height"] != plans[i]
            or plans[i]["stitches"] != d["geometry"]["stitches"]
            or plans[i]["operations"] != e["rules"][KEY]
        ):
            raise ValueError("Changed source")
        lookup = {}
        owners = {}
        rules = {}
        for j in peers[i]:
            v = plans[j]["operations"]
            owner = lookup.setdefault(compact(v), str(j))
            owners[str(j)] = owner
            rules[owner] = v
        result = blind.exe.legacy.transfer(d, e, rules)
        if result["solutions"][owners[str(i)]] != e["solutions"][KEY]:
            raise ValueError("Projection changed")
        return {"owners": owners, **result}

    tag = {
        "code": digest(Path(__file__)),
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "helpers": signature(
            (
                "transfer_typed_links",
                "predict_receiver",
                "free_pair_readout",
                "solve_local_seam_graph",
            )
        ),
    }
    store.stage(root, STUDY, tag, full, published, execute)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

"""Route two fixed signs before or after the legal optimization."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import predict_construction_mixture as old

dec = old.dec
store = old.store
STUDY = "regional_sign_plans"
SPEC = Path("docs/regional-signs.md")
PARENT = "a7e703463b3f54081e6eff3c6c3baab2ef6d279cbab2bcc80db0073a27331dd8"
FIT = "b35d9ff97be11e48179d40f49ec2ffeb8c522c6997a9f0a36eccacf66cc4f814"
GROUPS = ("height", "random")
ARMS = tuple(g + "_" + m for g in GROUPS for m in ("splice", "resolve"))


def partitions(bands, panels):
    band = np.asarray(bands)
    if len(band) != len(panels) or set(band) != {0, 1, 2, 3}:
        raise ValueError("Routing mismatch")
    top = band < 2
    random = top.copy()
    rng = np.random.default_rng(421)
    for mask in (panels, ~panels):
        random[mask] = rng.permutation(top[mask])
    return {"height": top, "random": random}


def choose(plans, required):
    if (
        len(plans) != 4
        or any("failure" in p for p in plans[:2])
        or (required and any("failure" in p for p in plans))
    ):
        return -1
    return max(
        (i for i, p in enumerate(plans) if "failure" not in p),
        key=lambda i: plans[i]["score"],
    )


def splice(search, bank, picks, z, mass):
    ids = search.offsets[:-1] + picks
    limits = search.A @ np.isin(search.ind, ids).astype(float)
    if np.any(limits < search.lo) or np.any(limits > search.hi):
        return {"failure": "address" if np.any(limits[search.start :]) else "budget"}
    f = search.unpack(ids, *search.costs(mass))
    v = {
        "actions": f["actions"],
        "picks": f["picks"],
        "mismatch": 0,
        "regret": round(f["fine"], 7),
    }
    v = dec.attach(search, v, bank, z)
    dec.check(search, bank, v, z, mass)
    return {**v, "score": float(mass[ids].sum())}


def construct(search, bank, parent, top, a, b, minus, plus, pilot):
    z = np.where(top[search.groups[parent]], plus[0], minus[0])
    mass = np.where(top[search.groups], plus[1], minus[1])
    picks = np.where(top, b["picks"], a["picks"])
    pasted = splice(search, bank, picks, z, mass)
    fresh = old.legal(search, z, mass, bank, pilot)
    if "failure" not in fresh:
        if "failure" not in pasted and fresh["score"] + 1e-5 < pasted["score"]:
            raise ValueError("Suboptimal regional solution")
        if np.array_equal(fresh["picks"], picks) and fresh != pasted:
            raise ValueError("Changed commands for identical solution")
    return pasted, fresh


def generate(i, prior, search, m, routing, scores):
    a, b = [prior["plans"]["shared_" + s] for s in ("minus", "plus")]
    minus, plus = [
        tuple(v[i - 1] for v in scores["shared_" + s]) for s in ("minus", "plus")
    ]
    for plan, (z, mass) in zip((a, b), (minus, plus), strict=True):
        if splice(search, m["bank"], np.asarray(plan["picks"]), z, mass) != plan:
            raise ValueError("Parent drift")
    if old.select(a, b) != prior["plans"]["shared"]:
        raise ValueError("Wrong whole plan")
    menus = {}
    selected = {}
    for k, top in routing.items():
        left, right = (
            construct(search, m["bank"], m["parent"], mask, a, b, minus, plus, i <= 8)
            for mask in (top, ~top)
        )
        for j, policy in enumerate(("splice", "resolve")):
            arm = k + "_" + policy
            menus[arm] = [left[j], right[j]]
            selected[arm] = choose([a, b, *menus[arm]], policy == "resolve")
    return {"mixed": menus, "selected": selected}


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = read(root / old.STUDY / "protocol.json")
    m, scores, paired = old.load_bank(
        root, features, data, serial, plain, tower, cells, FIT
    )
    if (
        cfg["fit"] != FIT
        or cfg["code"] != digest(Path(old.__file__))
        or cfg["paired"] != paired
    ):
        raise ValueError("Parent inputs changed")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    search = dec.Search(keys, vocab)
    routing = partitions(
        read(root / old.fit.STUDY / "all/done.json")["bands"], search.panels
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": paired,
        "archives": {old.STUDY: PARENT},
        "masks": {k: v.astype(int).tolist() for k, v in routing.items()},
        "modules": [
            digest(Path(t.__file__))
            for t in (old, old.prior, dec, old.fit, old.fit.loss, store)
        ],
        "helpers": dec.signature(
            (
                "plan_typed_links",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "train_typed_links",
                "read_bundle_roles",
            )
        ),
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(i, items[0], search, m, routing, scores),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in old.fit.height.ARGS:
        if k != "paired":
            cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))

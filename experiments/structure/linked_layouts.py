"""Search for distinct panel graphs with matched correlated or permuted scores."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import linked_scores as noise
from experiments.structure import predict_boundary_energy as prior
from experiments.structure import predict_design_inventory as previous

store = prior.store
dec = prior.dec
SPEC = Path("docs/linked-layouts.md")
STUDY = "linked_layouts"
ARMS = ("ranked", "linked", "permuted")
CONTROL = previous.CONTROL


def propose(search, initial, bank, raw, merged, draws):
    dec.check(search, bank, initial, raw, merged)
    base = search.costs(merged)

    def forbid(ids):
        return np.isin(search.codes, search.codes[ids])

    first = forbid(search.offsets[:-1] + np.array(initial["picks"]))
    out = {}
    for arm in ARMS:
        masks = [first]
        plans = []
        for delta in draws[arm]:
            cost, _ = search.costs(merged + delta)
            ids, error = search.next_plan(cost, masks, 0.0)
            if error:
                plans.append({"failure": error})
                continue
            masks.append(forbid(ids))
            z = search.unpack(ids, *base)
            p = {
                "actions": z["actions"],
                "picks": z["picks"],
                "mismatch": 0,
                "regret": round(z["fine"], 7),
            }
            v = dec.attach(search, p, bank, raw)
            dec.check(search, bank, v, raw, merged)
            plans.append(v)
        out[arm] = plans
    return out


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit = digest(root / prior.fit.STUDY / "all/done.json")
    cfg = read(root / prior.STUDY / "protocol.json")
    if cfg["code"] != digest(Path(prior.__file__)) or cfg["fit"] != fit:
        raise ValueError("Changed Joint")
    m, scores, source = prior.load_bank(
        root, features, data, serial, plain, tower, cells, fit
    )
    keys, vocab, y, _ = prior.fit.reg.train_rows(
        data, paired, {"paired": source}, 10000
    )
    if cfg["paired"] != source or prior.fit.reg.compact(
        [keys, vocab]
    ) != prior.fit.reg.compact([m["keys"], m["vocab"]]):
        raise ValueError("Different training options")
    search = dec.Search(keys, vocab)
    raw, merged = scores["joint"]
    perturb = noise.Linked(np.asarray(y), search.groups)
    tag = {
        "code": digest(Path(__file__)),
        "fit": fit,
        "paired": source,
        "archives": {prior.STUDY: CONTROL},
        "spec": digest(SPEC),
        "modules": [
            digest(Path(f.__file__)) for f in (store, prior, dec, noise, prior.fit)
        ],
        "helpers": dec.signature(
            (
                "plan_typed_links",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "train_typed_links",
                "boundary_bundles",
                "read_bundle_roles",
            )
        ),
    }

    def generate(i, items, sig):
        return {
            "lists": propose(
                search,
                items[0]["plans"]["joint"],
                m["bank"],
                raw[i - 1],
                merged[i - 1],
                perturb.sample(i),
            )
        }

    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in prior.fit.height.ARGS:
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

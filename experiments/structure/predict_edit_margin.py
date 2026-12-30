"""Enumerate the nearest changes of a graph under uniform rewards for changed keys."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import select_degree_plans as sel

store = sel.store
pred = sel.pred
dec = pred.dec
SPEC = Path("docs/edit-margin.md")
STUDY = "edit_margin"
SELECTION = "b7a79253145edacc381e55ec69775319228b2c8694397566c6fbec516ee4f08f"
ARMS = ("sum", "margin")
EPS = 1e-6


def enumerate_changes(search, base, fine, mode, width=4):
    """Indices are absolute option ids. Graph keys factor over the option groups."""
    if mode not in ARMS:
        raise ValueError("Unknown objective")
    first = float(fine[base].sum())
    original = search.codes[base]
    change = search.codes != original[search.groups]
    masks = [~change]
    plans = [base]
    calls = 0
    cost_last = 0.0
    while len(plans) < width:
        bonus = 0.0
        for _ in range(24):
            raw = fine - bonus * change
            # Recenter the transformed cost before using nonnegative cost pruning.
            cost = raw - np.minimum.reduceat(raw, search.offsets[:-1])[search.groups]
            ids, err = search.next_plan(cost, masks, 0.0)
            calls += 1
            if err:
                return plans, err, calls
            n = int(change[ids].sum())
            gap = float(fine[ids].sum()) - first
            residual = gap - bonus * n
            if n <= 0 or gap < -EPS or (bonus and residual > EPS):
                raise ValueError("Invalid graph margin")
            if mode == "sum" or abs(residual) <= EPS:
                value = gap if mode == "sum" else gap / n
                if value + 2 * EPS < cost_last:
                    raise ValueError("Out of order")
                cost_last = value
                plans.append(ids)
                masks.append(search.codes == search.codes[ids][search.groups])
                break
            bonus = gap / n
        else:
            return plans, "iterations", calls
    return plans, "width", calls


def propose(search, bank, baseline, raw, merged, judges):
    dec.check(search, bank, baseline, raw, merged)
    start = search.offsets[:-1]
    base = start + np.asarray(baseline["picks"])
    fine, broad = search.costs(merged)
    output = {}
    for mode in ARMS:
        ids_list, stop, calls = enumerate_changes(search, base, fine, mode)
        entries = []
        for ids in ids_list:
            v = search.unpack(ids, fine, broad)
            v.update(regret=v["fine"], mismatch=0)
            p = dec.attach(search, v, bank, raw)
            dec.check(search, bank, p, raw, merged)
            if not entries and any(
                p[k] != baseline[k]
                for k in ("actions", "stitches", "operations", "mode", "slots", "picks")
            ):
                raise ValueError("Height replay drift")
            p.update(
                changes=int((search.codes[ids] != search.codes[base]).sum()),
                vote=float((judges[ids] - judges[base]).sum()),
            )
            entries.append(p)
        output[mode] = {
            "entries": entries,
            "stop": stop,
            "calls": calls,
            "chosen": int(np.argmax([p["vote"] for p in entries])),
        }
    return output


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = read(root / sel.STUDY / "protocol.json")
    if cfg["code"] != digest(Path(sel.__file__)) or cfg["archives"] != sel.ARCHIVES:
        raise ValueError("Different ensemble")
    scores = {}
    metadata = None
    for module in (sel.prev, pred):
        m, bank, paired = module.load_bank(
            root,
            features,
            data,
            serial,
            plain,
            tower,
            cells,
            cfg["weights"][module.STUDY],
        )
        if paired != cfg["paired"] or (
            metadata is not None
            and (
                m != metadata
                or not np.array_equal(scores["height"][1], bank["height"][1])
            )
        ):
            raise ValueError("Unmatched banks")
        metadata = m
        scores.update(bank)
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    search = dec.Search(keys, vocab)
    judges = np.mean(
        [scores[k][1] for k in sel.ARMS if k != "height"], axis=0, dtype=float
    )
    raw, merged = scores["height"]
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": {pred.prior.STUDY: pred.CONTROL, sel.STUDY: SELECTION},
        "paired": paired,
        "weights": cfg["weights"],
        "modules": [
            digest(Path(v.__file__)) for v in (sel, sel.prev, pred, store, dec)
        ],
        "helpers": dec.signature(
            (
                "boundary_bundles",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "plan_typed_links",
                "train_typed_links",
                "read_bundle_roles",
            )
        ),
    }

    def generate(i, items, sig):
        height, chosen = items
        if chosen["input"][pred.prior.STUDY] != sig[pred.prior.STUDY]:
            raise ValueError("Wrong Height case")
        return {
            "plans": propose(
                search,
                m["bank"],
                height["plans"]["height"],
                raw[i - 1],
                merged[i - 1],
                judges[i - 1],
            )
        }

    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in pred.fit.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

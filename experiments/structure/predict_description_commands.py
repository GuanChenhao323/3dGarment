"""Predict only operation refinements on clamped single-view layouts."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read

from experiments.structure import predict_description_programs as pred

store = pred.store
fit = pred.fit
dec = pred.dec
original = pred.original
prior = pred.prior
CONTROL = pred.CONTROL
STUDY = "description_commands"
SPEC = Path("docs/description-commands.md")
ARMS = (*pred.ARMS, "joint", "mode")


def issue(plan, decoder, bank, scores, idx, available):
    if not plan.get("actions"):
        raise ValueError("Archived Joint plan missing")
    rules = {}
    for k, (raw, _) in scores.items():
        v = dec.attach(decoder, plan, bank, raw[idx])
        if any(
            v[m] != plan[m] for m in ("picks", "actions", "stitches", "mode", "slots")
        ):
            raise ValueError("Different structure or mode")
        rules[k] = v["operations"]
    if rules["joint"] != plan["operations"]:
        raise ValueError("Different Joint refinement")
    rules["mode"] = plan["mode"]
    if not available and any(rules[k] != rules["aligned"] for k in ("silent", "shift")):
        raise ValueError("Missing text affected operation")
    if set(rules) != set(ARMS) or any(
        len(v) != len(plan["stitches"]) for v in rules.values()
    ):
        raise ValueError("Incomplete labels")
    return {"rules": rules, "available": bool(available)}


@torch.no_grad()
def run(
    features, data, serial, plain, root, tower, cells, words, trained, full, published
):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, scores, paired, mask = pred.load_bank(
        root, features, data, serial, plain, tower, cells, words, trained
    )
    previous = read(root / original.STUDY / "protocol.json")
    if (
        previous["paired"] != paired
        or previous["fit"] != digest(root / original.fit.STUDY / "all/done.json")
        or previous["code"] != digest(Path(original.__file__))
    ):
        raise ValueError("Joint fit drift")
    raw, merged = scores["joint"]
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    decoder = dec.Decoder(keys, vocab)
    search = dec.Search(keys, vocab)
    tag = {
        "code": digest(Path(__file__)),
        "fit": trained,
        "archives": {original.STUDY: CONTROL},
        "spec": digest(SPEC),
        "model": digest(Path(pred.__file__)),
        "paired": paired,
        "modules": [
            digest(Path(m.__file__)) for m in (store, prior, dec, fit, original)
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

    def generate(i, items, sig):
        dec.check(
            search, m["bank"], items[0]["plans"]["joint"], raw[i - 1], merged[i - 1]
        )
        return issue(
            items[0]["plans"]["joint"], decoder, m["bank"], scores, i - 1, mask[i - 1]
        )

    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("words", type=Path)
    p.add_argument("trained")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

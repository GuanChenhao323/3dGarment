"""Repeat the frozen typed-link fit with distinct PyTorch seeds and fixed labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_typed_links import (
    ARMS,
    SEED,
    Slots,
    backbone,
    batches,
    marginal_loss,
    order_hash,
    protocol,
    refine,
    train_rows,
)

SEEDS = (1214, 1215)


def fit_one(x, y, offsets, orig, seed, arm):
    torch.manual_seed(seed)
    model = Slots(x.size(1), [range(j) for j in orig["width"]])
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    orders = orig["orders"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    parent = torch.tensor(orig["parent"])
    hist = []
    for epoch, check in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != check:
            raise ValueError("Different batches")
        total = 0
        for idx in chunks:
            opt.zero_grad(set_to_none=True)
            loss = (
                marginal_loss(model, x[idx], y[idx], parent, len(orig["bank"]))
                if arm == "marginal"
                else model.loss(x[idx], y[idx])
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        hist.append(total / orig["n"])
        print(seed, arm, epoch + 1, hist[-1], flush=True)
    return model.state_dict(), hist


def run(features, data, serial, plain, paired, root, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    private(root)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    part = "first" if first else "all"
    src = root / "typed_fit"
    out = root / "typed_repeats"
    out.mkdir(exist_ok=True)
    srcmeta = protocol(data, plain, cfg)
    m = read(src / part / "done.json")
    if not (
        srcmeta == read(src / "protocol.json")
        and digest(src / "protocol.json") == m["source"]
        and m["n"] == (128 if first else 10000)
        and (first or m["orders"] == cfg["orders"])
        and digest(data / "program.npy")
        == read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Original inputs missing")
    stamp = {
        "code": digest(Path(__file__)),
        "helpers": {**srcmeta["helpers"], **signature(("train_typed_links",))},
        "plan": digest(Path("docs/typed-repeat.md")),
        "seeds": list(SEEDS),
        "original": [digest(src / s / "done.json") for s in ("first", "all")],
        "paired": cfg["paired"],
    }
    record_json(out / "protocol.json", stamp)
    h = digest(out / "protocol.json")
    if not first and read(out / "first/done.json")["source"] != h:
        raise ValueError("Different pilot")
    keys, vocab, y, offsets = train_rows(data, paired, cfg, m["n"])
    with np.load(data / "shapes.npz", allow_pickle=False) as s:
        bank, width, parent, targets, stats = refine(
            keys,
            vocab,
            y,
            offsets,
            s["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    if json.loads(json.dumps([keys, vocab, bank, width, parent.tolist(), stats])) != [
        m[k] for k in ("keys", "vocab", "bank", "width", "parent", "stats")
    ]:
        raise ValueError("Changed label space")
    path = out / part
    path.mkdir(exist_ok=True)
    fits = {}
    for seed in (SEED, *SEEDS) if first else SEEDS:
        for arm in ARMS:
            filename = f"{seed}_{arm}"
            if seed != SEED and (path / (filename + ".json")).exists():
                prev = read(path / (filename + ".json"))
                if (
                    prev["source"] != h
                    or digest(path / (filename + ".pt")) != prev["weights"]
                    or len(prev["loss"]) != len(m["orders"])
                ):
                    raise ValueError("Invalid completed fit")
                fits[filename] = prev
                continue
            state, history = fit_one(x, targets[arm], offsets, m, seed, arm)
            if seed == SEED:
                fit_file = src / part / (arm + ".pt")
                orig = torch.load(fit_file, map_location="cpu", weights_only=True)
                if not (
                    digest(fit_file) == m["fits"][arm]["hash"]
                    and history == m["fits"][arm]["loss"]
                    and orig.keys() == state.keys()
                    and all(torch.equal(state[k], orig[k]) for k in state)
                ):
                    raise ValueError("Original model failed to replay")
                continue
            f = path / (filename + ".pt")
            torch.save(state, f)
            fits[filename] = {"source": h, "weights": digest(f), "loss": history}
            record_json(path / (filename + ".json"), fits[filename])
    record_json(path / "done.json", {"source": h, "n": m["n"], "fits": fits})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

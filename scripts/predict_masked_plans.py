"""Replan an image using only its most confident first-pass predictions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_stitch_program import digest, read
from seam_fragments import signature
from train_masked_plans import ARMS, PLAN, Completion, backbone, pool, protocol


def retain(picks, confidence):
    active = np.asarray(picks) > 0
    if active.shape != confidence.shape or not np.isfinite(confidence).all():
        raise ValueError("Wrong confidence")
    shown = np.zeros(len(picks), bool)
    for mask in (active, ~active):
        ids = np.flatnonzero(mask)
        order = np.argsort(-confidence[ids], kind="stable")
        shown[ids[order[: len(ids) // 2]]] = True
    return shown


def hints(ids, offsets, starts, raw, merged, norm, marginal):
    labels = starts[ids].copy()
    if marginal:
        choice = merged[ids]
    else:
        for index, j in enumerate(ids):
            if starts[j + 1] - starts[j] > 1:
                labels[index] += np.argmax(raw[starts[j] : starts[j + 1]])
        choice = raw[labels]
    shown = retain(ids - offsets, choice - norm)
    return labels, shown


def decode(decoder, bank, raw, merged):
    return attach(decoder, decoder.decode(merged)["joint"], bank, raw)


def two_pass(model, x, decoder, bank, parent, arm):
    raw = model(x)
    merged = pool(raw, parent, len(bank))
    norms = pool(raw, model.group, len(decoder.keys))
    starts = np.searchsorted(parent.numpy(), np.arange(len(bank) + 1))
    labels = np.zeros(tuple(norms.shape), np.int64)
    visible = np.zeros_like(labels, dtype=bool)
    rows = []
    for i in range(len(x)):
        plan = decode(decoder, bank, raw[i].numpy(), merged[i].numpy())
        if "actions" in plan:
            offsets = decoder.offsets[:-1]
            ids = offsets + np.array(plan["picks"])
            labels[i], visible[i] = hints(
                ids,
                offsets,
                starts,
                raw[i].numpy(),
                merged[i].numpy(),
                norms[i].numpy(),
                arm == "marginal",
            )
            if not np.array_equal(parent.numpy()[labels[i]], ids):
                raise ValueError("Mismatched visible choices")
        rows.append(
            {"initial": plan, "hints": np.where(visible[i], labels[i], -1).tolist()}
        )
    mask = torch.from_numpy(visible)
    candidate = model(x, torch.from_numpy(labels), mask)
    final = torch.where(mask[:, model.group], raw, candidate)
    scores = pool(final, parent, len(bank))
    for i, r in enumerate(rows):
        r["revised"] = (
            decode(decoder, bank, final[i].numpy(), scores[i].numpy())
            if "actions" in r["initial"]
            else r["initial"]
        )
    return rows


@torch.no_grad()
def run(features, data, serial, plain, root, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    base, files = inputs(root / "typed_draw", "all", "plan_typed_links")
    fit = root / "masked_fit"
    src = fit / "all"
    m = read(src / "done.json")
    old = root / "typed_fit/all/done.json"
    if (
        protocol(data, plain, cfg) != read(fit / "protocol.json")
        or m["source"] != digest(fit / "protocol.json")
        or m["n"] != 10000
        or len(x) != 500
        or m["orders"] != cfg["orders"]
        or base["paired"] != cfg["paired"]
        or base["fit"] != digest(old)
    ):
        raise ValueError("Different study")
    previous = read(old)
    if any(previous[k] != m[k] for k in ("keys", "vocab", "width", "bank", "parent")):
        raise ValueError("Vocabulary mismatch")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, m["vocab"], strict=True)
    ]
    decoder = Decoder(keys, vocab)
    parent = torch.tensor(m["parent"])

    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "helpers": signature(
            (
                "train_masked_plans",
                "plan_typed_links",
                "train_typed_links",
                "train_aligned_quotas",
                "decode_boundary_bundles",
                "anonymous_pattern",
                "read_bundle_roles",
                "marginal_draw",
                "train_pair_readout",
            )
        ),
        "paired": cfg["paired"],
        "fit": digest(src / "done.json"),
        "original": digest(root / "typed_draw/all/done.json"),
    }
    ranks = PILOT if first else range(1, 501)
    rows = []
    for i in ranks:
        original = checked(root / "typed_draw", files, i)["plans"]["typed"]
        rows.append(
            {
                "rank": i,
                "input": files[f"case_{i:03d}.json"],
                "original": original,
                "runs": {},
            }
        )
    for arm in ARMS:
        model = Completion(x.size(1), m["width"])
        path = src / (arm + ".pt")
        if (
            digest(path) != m["fits"][arm]["hash"]
            or len(m["fits"][arm]["loss"]) != 18
            or not np.array_equal(decoder.groups[parent.numpy()], model.group.numpy())
        ):
            raise ValueError("Changed classifier")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        # Fixed eight-image batches make the two pilot slices bit-identical on replay.
        for j in range(0, len(rows), 8):
            group = rows[j : j + 8]
            result = two_pass(
                model,
                x[[r["rank"] - 1 for r in group]],
                decoder,
                m["bank"],
                parent,
                arm,
            )
            for r, v in zip(group, result, strict=True):
                r["runs"][arm] = v
        print(arm, len(rows), flush=True)
    out = root / "masked_draw"
    part = "first" if first else "all"
    if not published:
        seal(out, stamp, rows, first)
    saved, idx = inputs(out, part, Path(__file__).stem)
    if saved != stamp or any(
        checked(out, idx, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different predictions")
    print(digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

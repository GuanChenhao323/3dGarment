"""Blind panel-count and balancing interventions before frozen edge generation."""

import argparse
from pathlib import Path

import torch
from balance_panel_quotas import balance, status
from compare_vertex_transfer import inputs
from decode_planned_stitches import predict
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_joint_assignment import infer
from predict_joint_assignment import load as assignment
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_panel_counts import extract
from train_parallel_quotas import load
from train_planned_stitches import ARMS
from train_planned_stitches import load as decoders

STAGES = ("serial", "raw", "balanced", "previous_n")


def propose(model, z, n):
    scores = model.fields(z[None], n)[0].log_softmax(-1).numpy()
    raw = scores.argmax(-1).tolist()
    chosen, value = balance(scores)
    if status(chosen) not in ("ok", "length", "empty"):
        raise ValueError("Invalid DP")
    if status(raw) == "ok" and chosen != raw:
        s = sum(
            float(scores[i, j, q])
            for i, triple in enumerate(raw)
            for j, q in enumerate(triple)
        )
        if abs(s - value) > 1e-5:
            raise ValueError("Feasible mode lost")
    return raw, chosen


def batch(x, ids, rows, model, nets, match):
    z = model.image(x[[i - 1 for i in ids]])
    counts = (model.count(z).argmax(1) + 1).tolist()
    images = []
    plans = []
    proposals = []
    for i, r, h, n in zip(ids, rows, z, counts, strict=True):
        original = [list(v) for v in extract(r["greedy"]["geometry"]["actions"])]
        raw, balanced = propose(model, h, n)
        old = balanced if n == len(original) else propose(model, h, len(original))[1]
        bank = {"serial": original, "raw": raw, "balanced": balanced, "previous_n": old}
        lookup = {}
        item = {}
        for k, p in bank.items():
            key = tuple(map(tuple, p))
            ok = status(p)
            rec = {"plan": p, "status": ok}
            if ok == "ok":
                if key not in lookup:
                    lookup[key] = len(images)
                    images.append(i - 1)
                    plans.append(p)
                rec["index"] = lookup[key]
            item[k] = rec
        proposals.append(item)
    features = x[images]
    for a in ARMS:
        actions = [v["actions"] for v in predict(nets[a], features, plans, False)]
        joint = infer(match, features, actions)
        for r, item in zip(rows, proposals, strict=True):
            for k, v in item.items():
                if "index" not in v:
                    continue
                j = v["index"]
                if (
                    not extract(actions[j])
                    == extract(joint[j]["joint"])
                    == list(map(tuple, v["plan"]))
                ):
                    raise ValueError("Changed quotas")
                if k == "serial" and actions[j] != r["greedy"][a]["actions"]:
                    raise ValueError("Serial action drift")
                v[a] = {"original": actions[j], "joint": joint[j]["joint"]}
    for item in proposals:
        for v in item.values():
            v.pop("index", None)
    return proposals


@torch.no_grad()
def run(features, data, serial, plain, fit, prior, matching, decode, out, first, small):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    match, x, cfg = assignment(features, data, serial, plain, matching, False)
    model = load(fit, data, plain, cfg, x, small)
    nets = decoders(prior, plain, data, cfg, x, False)
    dm, df = inputs(decode, "all", "decode_planned_stitches")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and (first or not small)
        and dm["fit"] == digest(prior / "all/done.json")
        and dm["paired"] == cfg["paired"]
    ):
        raise ValueError("Mismatched validation")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "train_parallel_quotas",
                    "balance_panel_quotas",
                    "train_panel_counts",
                    "train_planned_stitches",
                    "decode_planned_stitches",
                    "train_joint_assignment",
                    "predict_joint_assignment",
                    "draw_port_stream",
                    "train_pair_readout",
                )
            ),
            "paired": cfg["paired"],
            "decoder": digest(decode / "all/done.json"),
            "matching": digest(matching / "done.json"),
            "small": small,
            "weights": digest(fit / ("first" if small else "all") / "done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "decode_parallel_quotas")[1]
    files = {}
    for start in range(113, 121 if first else 501, 8):
        ids = list(range(start, min(start + 8, 501)))
        if pilot and start == 113:
            for i in ids:
                name = f"case_{i:03d}.json"
                if checked(out, pilot, i)["input"] != df[name]:
                    raise ValueError("Changed pilot")
                files[name] = digest(out / name)
            continue
        items = batch(x, ids, [checked(decode, df, i) for i in ids], model, nets, match)
        for i, item in zip(ids, items, strict=True):
            name = f"case_{i:03d}.json"
            record_json(
                out / name,
                {"rank": i, "source": stamp, "input": df[name], "plans": item},
            )
            files[name] = digest(out / name)
        if start % 64 == 49:
            print(start, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "fit",
        "prior",
        "matching",
        "decode",
        "out",
    ):
        ap.add_argument(k, type=Path)
    for opt in ("--first", "--small"):
        ap.add_argument(opt, action="store_true")
    run(**vars(ap.parse_args()))

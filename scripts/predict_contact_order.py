"""Seal both blind searches and their surviving branches before scoring."""

import argparse
from pathlib import Path

import torch
from beam_anonymous import search
from beam_prefix import choices
from compare_external_fronts import get
from direct_gather_mode import finish
from draw_external_fronts import SAMPLE, N, images, roster
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from trace_panel_search import Observe, replay_tree
from train_contact_order import ARMS
from train_pair_readout import backbone
from train_port_stream import Plan

SOURCES = ("internal", "original", "foreground")


def pack_tree(node):
    return [[k, pack_tree(node[k])] for k in sorted(node)]


def unpack_tree(values):
    return {k: unpack_tree(v) for k, v in values}


def restore(fit, plain, x, cfg, small):
    q = read(fit / "protocol.json")
    root = fit / ("first" if small else "all")
    proof = read(root / "done.json")
    meta = read(root / "protocol.json")
    if (
        q["source"] != digest(plain / "done.json")
        or q["paired"] != cfg["paired"]
        or q["helpers"] != signature(q["helpers"])
        or q["code"] != digest(Path(__file__).with_name("train_contact_order.py"))
        or proof["source"] != digest(fit / "protocol.json")
        or proof["protocol"] != digest(root / "protocol.json")
        or meta["source"] != proof["source"]
        or meta["items"] != (128 if small else 10000)
        or (not small and meta["orders"] != cfg["orders"])
    ):
        raise ValueError("Unexpected weights")
    models = {}
    signatures = []
    for m in ARMS:
        details = root / (m + ".json")
        weights = root / (m + ".pt")
        a = read(details)
        if (
            proof["files"][m] != digest(details)
            or a["source"] != proof["protocol"]
            or a["weights"] != digest(weights)
            or len(a["history"]) != len(meta["orders"])
        ):
            raise ValueError("Wrong training protocol")
        signatures.append(
            (a["initial"], [(b["events"], b["steps"]) for b in a["history"]])
        )
        model = Plan(x.size(1))
        model.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
        models[m] = model.eval()
    if signatures[0] != signatures[1]:
        raise ValueError("Unmatched starts or budgets")
    return models, digest(root / "done.json")


def predict(net, x):
    with Observe() as observer:
        beams = search(net, x)
    ans = []
    for i, b in enumerate(beams):
        root = replay_tree(observer.selected, i, b)
        data = pack_tree(root)
        if unpack_tree(data) != root:
            raise ValueError("Lost a surviving prefix")
        ans.append({"beam": b, "pick": choices(b)["mean"], "tree": data})
    return ans


@torch.no_grad()
def run(features, data, serial, plain, fit, raw, filtered, out, first, small):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not out.resolve().is_relative_to(Path.home().resolve()) or (small and not first):
        raise ValueError("Check private paths and split")
    _, x, cfg = backbone(features, data, serial, plain, "val")
    nets, source = restore(fit, plain, x, cfg, small)
    state = torch.load(plain / "final.pt", map_location="cpu", weights_only=True)
    cases = roster()
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "paired": cfg["paired"],
            "code": digest(Path(__file__)),
            "small": small,
            "fit": source,
            "helpers": signature(
                (
                    "train_contact_order",
                    "trace_panel_search",
                    "beam_anonymous",
                    "anonymous_pattern",
                    "draw_external_fronts",
                    "mate_image_features",
                    "beam_prefix",
                    "train_pair_readout",
                    "train_port_stream",
                )
            ),
            "external": [digest(d / "all/done.json") for d in (raw, filtered)],
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Changed pilot")
    saved = {}
    for arm in SOURCES:
        internal = arm == "internal"
        step = 8 if internal else N
        if not internal:
            root = raw if arm == "original" else filtered
            meta, h = get(root)
            if (
                meta["cases"] != cases
                or meta.get("foreground", False) != (arm == "foreground")
                or meta["paired"] != cfg["paired"]
            ):
                raise ValueError("Changed roster")
        for start in range(0, step if first else N * SAMPLE, step):
            if internal:
                img = x[start : start + step]
                hashes = [None] * step
            else:
                hashes, keep, img = images(
                    cases[start : start + step], state, arm == "foreground"
                )
                if len(keep) != step or any(
                    checked(root, h, start + j + 1)["image"] != v
                    for j, v in enumerate(hashes)
                ):
                    raise ValueError("Changed image")
            results = {m: predict(net, img) for m, net in nets.items()}
            for j, v in enumerate(hashes):
                i = start + j + 1
                name = f"{arm}_{i:03d}.json"
                row = {
                    "rank": i,
                    "input": arm,
                    "source": stamp,
                    "image": v,
                    **{m: results[m][j] for m in ARMS},
                }
                f = out / name
                if not first and start == 0:
                    if digest(f) != pilot["files"][name] or read(f) != row:
                        raise ValueError("Changed pilot")
                else:
                    record_json(f, row)
                saved[name] = digest(f)
            print(arm, start + step, flush=True)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("features", "data", "serial", "plain", "fit", "raw", "filtered", "out"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))

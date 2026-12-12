"""Apply a fixed or event-indexed visual residual without access to validation targets."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from predict_serial_plain import render
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_visual_query import MODES, QueryHead, helpers


@torch.no_grad()
def propose(net, x, head):
    cells = head.cells(x)
    first = None

    def add(module, args, output):
        nonlocal first
        (h,) = args
        if h.ndim != 2 or h.size(0) != len(x):
            raise ValueError("Expected one state per image")
        if first is None:
            first = h[:, None]
        return output + head(h[:, None], cells, first).squeeze(1)

    hook = net.next_event.register_forward_hook(add)
    try:
        return net.propose(x, True)
    finally:
        hook.remove()


def run(features, data, serial, plain, pred, fit, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    saved = read(pred / "sealed.json")
    path = digest(plain / "done.json")
    meta = read(fit / "protocol.json")
    if (
        meta["source"] != path
        or meta["training"] != cfg
        or meta["helpers"] != helpers()
        or saved["fit"] != path
        or saved["paired"] != cfg["paired"]
        or len(x) != (32 if cfg["pilot"] else 500)
        or any(
            saved["files"][k] != digest(pred / k) for k in ("draw.json", "paths.json")
        )
    ):
        raise ValueError("Changed predictions")
    baseline = read(pred / "paths.json")
    if (
        net.propose(x, True) != baseline
        or propose(net, x, QueryHead("query").eval()) != baseline
    ):
        raise ValueError("Zero correction changed decoding")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "base": digest(pred / "sealed.json"),
            "training": digest(fit / "protocol.json"),
            "helpers": signature(
                (
                    "predict_serial_plain",
                    "score_stitch_program",
                    "anonymous_pattern",
                    "predict_anonymous",
                    "train_visual_query",
                )
            ),
        },
    )
    for mode in MODES:
        ck = fit / (mode + ".pt")
        proof = read(fit / (mode + ".json"))
        if (
            proof["source"] != digest(fit / "protocol.json")
            or proof["weights"] != digest(ck)
            or proof["mode"] != mode
            or len(proof["history"]) != len(cfg["orders"])
        ):
            raise ValueError("Mismatched weights")
        head = QueryHead(mode)
        head.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        head.eval()
        paths = propose(net, x, head)
        drawings = [render(net, x[i : i + 1], v, i + 1) for i, v in enumerate(paths)]
        if len(paths) != len(x):
            raise ValueError("Dropped inputs")
        dest = out / mode
        dest.mkdir(exist_ok=True)
        record_json(dest / "paths.json", paths)
        record_json(dest / "draw.json", drawings)
        record_json(
            dest / "sealed.json",
            {
                "mode": mode,
                "source": digest(out / "protocol.json"),
                "fit": digest(fit / (mode + ".json")),
                "files": {k: digest(dest / k) for k in ("paths.json", "draw.json")},
            },
        )
        print(
            mode, len(paths), dict(Counter(d["status"] for d in drawings)), flush=True
        )
    if net.propose(x, True) != baseline:
        raise ValueError("Stale scoring hook")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "pred", "fit", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))

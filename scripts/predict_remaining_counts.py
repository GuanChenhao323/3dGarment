"""Decode with soft count guidance. The reference arm requires previously sealed blind outputs."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from anonymous_pattern import CLOSE, NEXT, OPEN
from predict_serial_plain import render
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from train_pair_readout import backbone
from train_remaining_counts import CountModel, Residual, helpers

BLIND = ("prefix", "forecast", "shifted")
ORACLE = "true_counts"


def increment(prev):
    return torch.stack((prev == NEXT, (prev >= OPEN) & (prev < CLOSE)), 1).long()


@torch.no_grad()
def propose(net, x, head, totals):
    """Consume only the previous chosen token, including any mask correction."""
    progress = torch.zeros((len(x), 2), dtype=torch.long)
    if totals is not None and (totals.shape != progress.shape or (totals < 0).any()):
        raise ValueError("Wrong totals")

    def advance(module, args):
        (token,) = args
        if token.shape != (len(x), 1):
            raise ValueError("Expected one previous event")
        progress.add_(increment(token[:, 0]))

    def add(module, args, output):
        (h,) = args
        return output + head(h, progress if totals is None else totals - progress)

    pre = net.action.register_forward_pre_hook(advance)
    hook = net.next_event.register_forward_hook(add)
    try:
        return net.propose(x, True)
    finally:
        pre.remove()
        hook.remove()


def verify(folder, modes):
    seal = read(folder / "done.json")
    source = digest(folder / "protocol.json")
    if seal["source"] != source or set(seal["files"]) != set(modes):
        raise ValueError("Incomplete run")
    draws = {}
    for mode in modes:
        root = folder / mode
        proof = read(root / "sealed.json")
        if (
            proof["source"] != source
            or proof["mode"] != mode
            or seal["files"][mode] != digest(root / "sealed.json")
            or set(proof["files"]) != {"paths.json", "draw.json", "counts.json"}
            or any(digest(root / k) != v for k, v in proof["files"].items())
        ):
            raise ValueError("Changed drawings")
        draws[mode] = read(root / "draw.json")
    return draws


def targets(case):
    panels, seams = structure(json.loads(case["geometry_text"]))
    return [len(panels) - 1, len(seams)]


@torch.no_grad()
def run(features, data, serial, plain, pred, fit, out, reference):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    saved = read(pred / "sealed.json")
    path = digest(plain / "done.json")
    meta = read(fit / "protocol.json")
    trained = read(fit / "done.json")
    stamp = digest(fit / "protocol.json")
    if (
        meta["source"] != path
        or meta["training"] != cfg
        or meta["helpers"] != helpers()
        or saved["fit"] != path
        or saved["paired"] != cfg["paired"]
        or len(x) != 500
        or trained["source"] != stamp
        or any(
            saved["files"][k] != digest(pred / k) for k in ("draw.json", "paths.json")
        )
    ):
        raise ValueError("Wrong baseline")

    def load(name, head):
        ck = fit / (name + ".pt")
        marker = fit / (name + ".json")
        proof = read(marker)
        if (
            trained["files"][name] != digest(marker)
            or proof["source"] != stamp
            or proof["weights"] != digest(ck)
            or proof["mode"] != name
            or len(proof["history"]) != len(meta["orders"])
        ):
            raise ValueError("Changed training")
        head.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        return head.eval()

    protocol = {
        "code": digest(Path(__file__)),
        "base": digest(pred / "sealed.json"),
        "model": digest(fit / "done.json"),
        "helpers": signature(
            (
                "predict_serial_plain",
                "anonymous_pattern",
                "anonymous_model",
                "train_remaining_counts",
                "stitch_topology",
                "score_coupled_images",
            )
        ),
    }
    n = 8 if meta["small"] else 500
    remaining = load("remaining", Residual())
    if reference:
        verify(out / "blind", BLIND)
        paired, refs = reference
        if (
            read(out / "blind/protocol.json") != protocol
            or digest(paired / "paired.json") != cfg["paired"]
        ):
            raise ValueError("Blind predictions must precede reference access")
        protocol.update(blind=digest(out / "blind/done.json"), reference=digest(refs))
        counts = torch.tensor([targets(c) for c in cohort(paired, refs)[:n]])
        arms = {ORACLE: (remaining, counts)}
        folder = out / "diagnostic"
    else:
        if propose(
            net, x, Residual().eval(), torch.zeros((len(x), 2), dtype=torch.long)
        ) != read(pred / "paths.json"):
            raise ValueError("Zero correction changed greedy generation")
        forecast = load("forecast", CountModel(x.shape[1]))
        logits = forecast(x[:n], net.image(x[:n]))
        if not all(t.isfinite().all() for t in logits):
            raise ValueError("Nonfinite count forecast")
        counts = torch.stack([t.argmax(1) for t in logits], 1)
        arms = {
            "prefix": (load("prefix", Residual()), None),
            "forecast": (remaining, counts),
            "shifted": (remaining, counts.roll(1, 0)),
        }
        folder = out / "blind"
    folder.mkdir(exist_ok=True, parents=True)
    record_json(folder / "protocol.json", protocol)
    sealed = {}
    for m, (head, totals) in arms.items():
        paths = propose(net, x[:n], head, totals)
        draws = [render(net, x[i : i + 1], v, i + 1) for i, v in enumerate(paths)]
        if len(draws) != n:
            raise ValueError("Lost inputs")
        dest = folder / m
        dest.mkdir(exist_ok=True)
        files = {}
        for k, v in (
            ("draw.json", draws),
            ("paths.json", paths),
            ("counts.json", None if totals is None else totals.tolist()),
        ):
            record_json(dest / k, v)
            files[k] = digest(dest / k)
        record_json(
            dest / "sealed.json",
            {"mode": m, "source": digest(folder / "protocol.json"), "files": files},
        )
        sealed[m] = digest(dest / "sealed.json")
        print(m, n, dict(Counter(d["status"] for d in draws)), flush=True)
    record_json(
        folder / "done.json",
        {"source": digest(folder / "protocol.json"), "files": sealed},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "pred", "fit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--reference", nargs=2, type=Path, metavar=("PAIRED", "REFS"))
    run(**vars(ap.parse_args()))

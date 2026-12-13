"""Beam search for the frozen projected-image decoder with branch-local count state."""

import argparse
from pathlib import Path

import torch
from beam_anonymous import BATCH, WIDTH, search
from predict_remaining_counts import BLIND, increment, verify
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from train_pair_readout import backbone
from train_remaining_counts import Residual, helpers


def sources():
    return {
        **helpers(),
        **signature(
            ("beam_anonymous", "predict_remaining_counts", "predict_stitch_program")
        ),
    }


class Prefix(nn.Module):
    """Carry the progress tensor beside the LSTM states through beam reindexing."""

    def __init__(self, net, head):
        super().__init__()
        self.net = net
        self.head = head

    def image(self, x):
        return self.net.image(x)

    def features(self, image, prev, state):
        return self.net.features(image, prev, state), prev

    def forward_plan(self, inputs, memory):
        z, prev = inputs
        progress = increment(prev[:, 0])[None]
        if memory is not None:
            progress = progress + memory[-1]
            memory = memory[:-1]
        h, mem = self.net.forward_plan(z, memory)
        return torch.cat([h, progress.transpose(0, 1).to(h)], 2), (*mem, progress)

    def next_event(self, h):
        return self.net.next_event(h[:, :-2]) + self.head(h[:, :-2], h[:, -2:].long())


def load(features, data, serial, plain, counts, blind):
    net, x, cfg = backbone(features, data, serial, plain, "val")
    meta = read(counts / "protocol.json")
    trained = read(counts / "done.json")
    model = read(counts / "prefix.json")
    src = read(blind / "protocol.json")
    prior = verify(blind, BLIND)["prefix"]
    paths = read(blind / "prefix/paths.json")
    if (
        not len(prior) == len(paths) == len(x) == 500
        or meta["small"]
        or meta["training"] != cfg
        or meta["source"] != digest(plain / "done.json")
        or meta["helpers"] != helpers()
        or trained["source"] != digest(counts / "protocol.json")
        or model["mode"] != "prefix"
        or trained["files"]["prefix"] != digest(counts / "prefix.json")
        or model["weights"] != digest(counts / "prefix.pt")
        or model["source"] != trained["source"]
        or len(model["history"]) != len(cfg["orders"])
        or meta["orders"] != cfg["orders"]
        or src["model"] != digest(counts / "done.json")
        or src["helpers"] != signature(src["helpers"])
        or src["code"]
        != digest(Path(__file__).with_name("predict_remaining_counts.py"))
    ):
        raise ValueError("Changed projected prefix model")
    head = Residual()
    head.load_state_dict(
        torch.load(counts / "prefix.pt", weights_only=True, map_location="cpu")
    )
    return Prefix(net, head).eval(), x, cfg, paths


def choices(candidates):
    if not candidates:
        return {"sum": None, "mean": None}
    return {
        "sum": 0,
        "mean": max(
            range(len(candidates)),
            key=lambda j: candidates[j]["logp"] / len(candidates[j]["actions"]),
        ),
    }


def verify_greedy(paths, check):
    for old, row in zip(paths, check, strict=True):
        if bool(row) != (old["status"] == "ok") or (
            row and row[0]["actions"] != old["actions"]
        ):
            raise ValueError("Prefix replay mismatch")


def run(features, data, serial, plain, counts, blind, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg, greedy = load(features, data, serial, plain, counts, blind)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": sources(),
            "blind": digest(blind / "done.json"),
            "paired": cfg["paired"],
            "width": WIDTH,
            "batch": BATCH,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    n = 8 if first else 500
    for start in range(0, n, BATCH):
        chunk = x[start : start + BATCH]
        path = out / f"batch_{start + 1:03d}.json"
        if not path.exists():
            check = search(net, chunk, 1)
            verify_greedy(greedy[start : start + len(chunk)], check)
            candidates = search(net, chunk, WIDTH)
            record_json(
                path,
                {
                    "source": stamp,
                    "start": start,
                    "one": check,
                    "beam": candidates,
                    "picks": [choices(v) for v in candidates],
                },
            )
        saved = read(path)
        if (
            saved["source"] != stamp
            or saved["start"] != start
            or len(saved["beam"]) != len(chunk)
            or saved["picks"] != [choices(v) for v in saved["beam"]]
        ):
            raise ValueError("Wrong search")
        verify_greedy(greedy[start : start + len(chunk)], saved["one"])
        files[path.name] = digest(path)
        if start % 80 == 0:
            print(start + len(chunk), flush=True)
    part = out / ("first" if first else "all")
    part.mkdir(exist_ok=True)
    record_json(part / "done.json", {"source": stamp, "files": files, "n": n})
    print("complete", n, flush=True)


def archive(root, part):
    cfg = read(root / "protocol.json")
    proof = read(root / part / "done.json")
    stamp = digest(root / "protocol.json")
    n = 8 if part == "first" else 500
    if (
        cfg["helpers"] != sources()
        or cfg["code"] != digest(Path(__file__))
        or proof["source"] != stamp
        or proof["n"] != n
        or cfg["width"] != WIDTH
        or cfg["batch"] != BATCH
    ):
        raise ValueError("Changed model")
    rows = []
    for i in range(0, n, BATCH):
        f = root / f"batch_{i + 1:03d}.json"
        if digest(f) != proof["files"][f.name]:
            raise ValueError("Changed candidates")
        b = read(f)
        if b["source"] != stamp or b["start"] != len(rows):
            raise ValueError("Wrong batch")
        for g, beam, pick in zip(b["one"], b["beam"], b["picks"], strict=True):
            if pick != choices(beam) or len(g) > 1 or len(beam) > WIDTH:
                raise ValueError("Invalid selection")
            rows.append({"rank": len(rows) + 1, "one": g, "beam": beam, "picks": pick})
    if len(rows) != n:
        raise ValueError("Missing input")
    return cfg, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "data", "serial", "plain", "counts", "blind", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

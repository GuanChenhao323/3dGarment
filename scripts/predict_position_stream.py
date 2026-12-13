"""Generate complete and position-only beams from images before reading any target."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import CLOSE, OPEN
from beam_anonymous import search
from beam_prefix import choices
from direct_gather_mode import finish
from predict_joint_assignment import infer, load
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from train_joint_assignment import strip
from train_port_stream import Plan
from train_position_stream import STREAMS, sources


class PositionOnly(nn.Module):
    def __init__(self, proj):
        super().__init__()
        self.proj = proj

    def forward(self, h):
        z = self.proj(h)
        ids = torch.arange(z.size(-1))
        return z.masked_fill(((ids > OPEN) & (ids < CLOSE)) | (ids > CLOSE), -1e9)


def restore(folder, cfg, plain, x, first):
    meta = read(folder / "protocol.json")
    done = read(folder / "done.json")
    if (
        meta["source"] != digest(plain / "done.json")
        or meta["paired"] != cfg["paired"]
        or meta["helpers"] != sources()
        or done["source"] != digest(folder / "protocol.json")
        or set(done["files"]) != set(STREAMS)
        or (meta["small"] and not first)
        or (not meta["small"] and meta["orders"] != cfg["orders"])
    ):
        raise ValueError("Wrong stream models")
    nets = {}
    for m in STREAMS:
        mark = folder / (m + ".json")
        detail = read(mark)
        f = folder / (m + ".pt")
        if (
            done["files"][m] != digest(mark)
            or detail["weights"] != digest(f)
            or detail["mode"] != m
            or detail["source"] != done["source"]
            or len(detail["history"]) != len(meta["orders"])
        ):
            raise ValueError("Changed stream checkpoint")
        net = Plan(x.size(1))
        net.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
        if m == "classes":
            net.next_event = PositionOnly(net.next_event)
        nets[m] = net.eval()
    return nets


def generate(net, m, models, x):
    greedy = search(net, x, 1)
    beams = search(net, x)
    output = []
    items = []
    ids = []
    for i, (one, beam) in enumerate(zip(greedy, beams, strict=True)):
        output.append({"one": one, "beam": beam, "picks": choices(beam)})
        for p in one + beam:
            if m == "classes" and strip(p["actions"]) != p["actions"]:
                raise ValueError("Non-class event")
            items.append(p)
            ids.append(i)
    for start in range(0, len(items), 16):
        block = items[start : start + 16]
        values = infer(
            models, x[ids[start : start + 16]], [p["actions"] for p in block]
        )
        for p, v in zip(block, values, strict=True):
            p.update(v)
    return output


def helpers():
    return signature(
        (
            "predict_position_stream",
            "predict_joint_assignment",
            "beam_anonymous",
            "beam_prefix",
            "train_position_stream",
            "train_joint_assignment",
            "train_port_stream",
        )
    )


def run(features, data, serial, plain, fit, stream, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models, x, cfg = load(features, data, serial, plain, fit, first)
    nets = restore(stream, cfg, plain, x, first)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or read(stream / "protocol.json")["small"]
        != read(fit / "protocol.json")["small"]
    ):
        raise ValueError("Wrong output or split")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "helpers": helpers(),
            "paired": cfg["paired"],
            "fit": digest(fit / "done.json"),
            "stream": digest(stream / "done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    n = 8 if first else 500
    for start in range(0, n, 8):
        rows = {
            m: generate(net, m, models, x[start : start + 8]) for m, net in nets.items()
        }
        for j in range(len(x[start : start + 8])):
            i = start + j + 1
            f = out / f"case_{i:03d}.json"
            record_json(
                f, {"rank": i, "source": stamp, **{m: v[j] for m, v in rows.items()}}
            )
            files[f.name] = digest(f)
        if start % 80 == 0:
            print(start + j + 1, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "fit", "stream", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

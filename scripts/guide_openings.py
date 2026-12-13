"""Contrast image and mean-training contexts on whole actions or the opening decision."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import CLOSE, OPEN
from beam_anonymous import search
from beam_prefix import choices
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_completed_pairs import restore
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_pair_readout import backbone

MODES = ("sharp", "all", "open")
GAIN = 0.5


def adjust(a, b, mode):
    if mode == "sharp":
        return (1 + GAIN) * a
    if mode == "all":
        return a + GAIN * (a - b)
    if mode != "open":
        raise ValueError("Unknown guide")

    def odds(logits):
        other = torch.cat((logits[:, :OPEN], logits[:, CLOSE:]), 1)
        return logits[:, OPEN:CLOSE].logsumexp(1) - other.logsumexp(1)

    out = a.clone()
    out[:, OPEN:CLOSE] += GAIN * (odds(a) - odds(b))[:, None]
    return out


class Contrast(torch.nn.Module):
    def __init__(self, net, mean, mode):
        super().__init__()
        self.net = net
        self.register_buffer("mean", mean)
        self.mode = mode

    def image(self, x):
        return self.net.image(x)

    def features(self, x, prev, state):
        return (
            self.net.features(x, prev, state),
            self.net.features(self.mean.expand_as(x), prev, state),
        )

    def forward_plan(self, inputs, memory):
        # Pack histories on the layer axis. Beam search permutes both along axis 1.
        states = []
        outputs = []
        for i, v in enumerate(inputs):
            last = (
                None
                if memory is None
                else tuple(m.chunk(2, 0)[i].contiguous() for m in memory)
            )
            y, s = self.net.forward_plan(v, last)
            outputs.append(y)
            states.append(s)
        return torch.cat(outputs, 2), tuple(
            torch.cat(t, 0) for t in zip(*states, strict=True)
        )

    def next_event(self, y):
        a, b = y.chunk(2, dim=1)
        return adjust(self.net.next_event(a), self.net.next_event(b), self.mode)


@torch.no_grad()
def run(features, data, serial, plain, prior, trained, pred, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    _, train, other = backbone(features, data, serial, plain, "train")
    nets, _ = restore(trained, prior, cfg, x, False)
    net = nets["detached"][0]
    mean = net.image(train).mean(0, keepdim=True)
    part = "first" if first else "all"
    meta, files = inputs(pred, part, "predict_completed_pairs")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg != other
        or len(train) != 10000
        or len(x) != 500
        or meta["fit"] != digest(trained / "done.json")
    ):
        raise ValueError("Wrong checkpoints")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta["helpers"],
                **signature(
                    (
                        "predict_completed_pairs",
                        "beam_anonymous",
                        "beam_prefix",
                        "train_pair_readout",
                        "train_port_stream",
                    )
                ),
            },
            "pred": digest(pred / "protocol.json"),
            "train": cfg["images"],
            "gain": GAIN,
            "mean": mean.tolist(),
            "width": 8,
        },
    )
    stamp = digest(out / "protocol.json")
    sealed = {}
    n = 8 if first else len(x)
    for lo in range(0, n, 8):
        block = x[lo : lo + 8]
        results = {m: search(Contrast(net, mean, m).eval(), block, 8) for m in MODES}
        if not lo:
            old = search(net, block, 8)
        for i in range(lo, min(n, lo + 8)):
            p = checked(pred, files, i + 1)
            f = out / f"case_{i + 1:03d}.json"
            if not lo and old[i] != p["plain"]["beam"]:
                raise ValueError("Different Plain")
            row = {
                "rank": i + 1,
                "source": stamp,
                "input": files[f.name],
                "plain": p["plain"],
            }
            for m, t in results.items():
                row[m] = {"beam": t[i - lo], "picks": choices(t[i - lo])}
            record_json(f, row)
            sealed[f.name] = digest(f)
        if len(sealed) % 80 == 0:
            print(len(sealed), flush=True)
    finish(out, part, sealed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "prior", "trained", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

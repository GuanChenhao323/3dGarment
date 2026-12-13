"""Generate complete anonymous action sequences after dropping both auxiliary heads."""

import argparse
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_joint_assignment import load
from predict_position_stream import generate
from predict_position_stream import helpers as earlier
from predict_position_stream import restore as baseline
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_part_aux import STREAMS, WEIGHTS, sources
from train_port_stream import Plan


def helpers():
    return {
        **earlier(),
        **signature(
            (
                "predict_part_aux",
                "train_part_aux",
                "train_pair_readout",
                "draw_port_stream",
                "grade_stitch_vertex",
                "direct_gather_mode",
            )
        ),
    }


def verify_weights(net, reference):
    new = net.state_dict()
    old = reference.state_dict()
    if set(old) != set(new) or any(not torch.equal(new[k], old[k]) for k in old):
        raise ValueError("Changed baseline")


def archived(original, old, fit, cfg, part):
    p = read(original / "protocol.json")
    if (
        p["paired"] != cfg["paired"]
        or p["fit"] != digest(fit / "done.json")
        or p["stream"] != digest(old / "done.json")
        or p["helpers"] != earlier()
    ):
        raise ValueError("Changed predictions")
    return sealed(original, part)


def restore(folder, cfg, plain, x, first):
    meta = read(folder / "protocol.json")
    done = read(folder / "done.json")
    if (
        meta["weights"] != WEIGHTS
        or meta["source"] != digest(plain / "done.json")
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
            or any(h["panels"] != meta["count"] for h in detail["history"])
            or len(detail["history"]) != len(meta["orders"])
        ):
            raise ValueError("Changed stream checkpoint")
        net = Plan(x.size(1))
        net.load_state_dict(torch.load(f, weights_only=True, map_location="cpu"))
        nets[m] = net.eval()
    return nets


def run(features, data, serial, plain, fit, stream, old, original, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models, x, cfg = load(features, data, serial, plain, fit, first)
    nets = restore(stream, cfg, plain, x, first)
    verify_weights(nets.pop("plain"), baseline(old, cfg, plain, x, first)["dense"])
    part = "first" if first else "all"
    prior = archived(original, old, fit, cfg, part)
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
            "small": read(stream / "protocol.json")["small"],
            "original": digest(original / "protocol.json"),
            "paired": cfg["paired"],
            "fit": digest(fit / "done.json"),
            "stream": digest(stream / "done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "prior": digest(original / part / "done.json")},
    )
    files = {}
    n = 8 if first else 500
    for start in range(0, n, 8):
        rows = {
            m: generate(net, m, models, x[start : start + 8]) for m, net in nets.items()
        }
        for j in range(len(x[start : start + 8])):
            i = start + j + 1
            f = out / f"case_{i:03d}.json"
            control = checked(original, prior, i)["dense"]
            record_json(
                f,
                {
                    "rank": i,
                    "source": stamp,
                    "plain": control,
                    "input": prior[f.name],
                    **{m: v[j] for m, v in rows.items()},
                },
            )
            files[f.name] = digest(f)
        if start % 80 == 0:
            print(start + j + 1, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "fit",
        "stream",
        "old",
        "original",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

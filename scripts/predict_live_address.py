"""Generate blind beams, converting all addresses back to the original decoder alphabet."""

import argparse
from pathlib import Path

import torch
from beam_anonymous import search
from beam_prefix import choices
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_part_aux import helpers as baseline
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_live_address import VARIANTS, change, helpers
from train_pair_readout import backbone
from train_port_stream import Plan


def restore(folder, prior, cfg, x, first):
    info = read(folder / "protocol.json")
    done = read(folder / "done.json")
    if (
        done["source"] != digest(folder / "protocol.json")
        or info["helpers"] != helpers()
        or info["code"] != digest(Path(__file__).with_name("train_live_address.py"))
        or info["paired"] != cfg["paired"]
        or info["prior"] != digest(prior / "done.json")
        or info["orders"] != read(prior / "protocol.json")["orders"]
        or (info["small"] and not first)
        or not info["small"]
        and info["orders"] != cfg["orders"]
    ):
        raise ValueError("Changed experiment")
    nets = {}
    for m in VARIANTS:
        mark = folder / (m + ".json")
        proof = read(mark)
        ck = folder / (m + ".pt")
        if (
            proof["source"] != done["source"]
            or proof["weights"] != digest(ck)
            or done["files"][m] != digest(mark)
            or len(proof["history"]) != len(info["orders"])
            or proof["mode"] != m
            or any(
                z["events"] != done["changes"][m]["positions"] for z in proof["history"]
            )
        ):
            raise ValueError("Incomplete weights")
        net = Plan(x.size(1))
        net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        nets[m] = net.eval()
    return nets, info


def decode(beam, m):
    out = []
    for p in beam:
        t = change(p["actions"], m, True)
        if change(t, m) != p["actions"]:
            raise ValueError("Changed tokens")
        out.append({"actions": t, "code": p["actions"], "logp": p["logp"]})
    if choices(out) != choices(beam):
        raise ValueError("Different ranking")
    return {"beam": out, "picks": choices(out)}


def subset(b):
    if len(b["beam"]) > 8 or b["picks"] != choices(b["beam"]):
        raise ValueError("Baseline")
    return {
        "beam": [{k: p[k] for k in ("actions", "logp")} for p in b["beam"]],
        "picks": b["picks"],
    }


def run(features, data, serial, plain, prior, old, fit, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    nets, info = restore(fit, prior, cfg, x, first)
    part = "first" if first else "all"
    before = sealed(old, part)
    om = read(old / "protocol.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or info["source"] != digest(plain / "done.json")
        or om["helpers"] != baseline()
        or om["stream"] != digest(prior / "done.json")
        or om["paired"] != cfg["paired"]
        or info["small"] != om["small"]
        or len(x) != 500
    ):
        raise ValueError("Wrong control")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **info["helpers"],
                **om["helpers"],
                **signature(("beam_anonymous", "beam_prefix", "predict_part_aux")),
            },
            "small": info["small"],
            "paired": cfg["paired"],
            "old": digest(old / "protocol.json"),
            "fit": digest(fit / "done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "old": digest(old / part / "done.json")},
    )
    files = {}
    n = 8 if first else 500
    for start in range(0, n, 8):
        block = x[start : start + 8]
        beams = {m: search(net, block, 8) for m, net in nets.items()}
        for j in range(len(block)):
            i = start + j + 1
            f = out / f"case_{i:03d}.json"
            b = checked(old, before, i)
            record_json(
                f,
                {
                    "source": stamp,
                    "rank": i,
                    "input": before[f.name],
                    "plain": subset(b["plain"]),
                    **{m: decode(v[j], m) for m, v in beams.items()},
                },
            )
            files[f.name] = digest(f)
        if len(files) % 80 == 0:
            print(len(files), flush=True)
    if len(files) != n:
        raise ValueError("Missing cases")
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "prior", "old", "fit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

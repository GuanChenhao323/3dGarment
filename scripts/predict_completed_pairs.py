"""Seal blind paths and complete directed operations from paired causal states."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import context, decode_rule
from beam_anonymous import search
from beam_prefix import choices
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_part_aux import helpers as baseline
from predict_part_aux import restore as control
from predict_part_aux import verify_weights
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_completed_pairs import VARIANTS, helpers, paired
from train_pair_readout import Relation, backbone
from train_part_aux import states
from train_port_stream import Plan


def restore(folder, prior, cfg, x, first):
    info = read(folder / "protocol.json")
    done = read(folder / "done.json")
    if (
        done["source"] != digest(folder / "protocol.json")
        or info["helpers"] != helpers()
        or info["code"] != digest(Path(__file__).with_name("train_completed_pairs.py"))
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
                z["events"] != (11079 if info["small"] else 843748)
                or z["seams"] != (3971 if info["small"] else 301662)
                for z in proof["history"]
            )
        ):
            raise ValueError("Incomplete weights")
        net = Plan(x.size(1))
        pair = Relation()
        weights = torch.load(ck, map_location="cpu", weights_only=True)
        net.load_state_dict(weights["net"])
        pair.load_state_dict(weights["head"])
        nets[m] = (net.eval(), pair.eval())
    return nets, info


def read_pair(net, head, img, block):
    j = block["picks"]["mean"]
    if j is None:
        return []
    t = block["beam"][j]["actions"]
    rows = torch.tensor([[k, *s[:3]] for k, s in zip(t, context(t), strict=True)])
    ix, _ = paired(t)
    z = states(net, img, rows[None])[0]
    scores = head(z[ix])
    return [decode_rule(s) for s in scores.tolist()]


def subset(b):
    if len(b["beam"]) > 8 or b["picks"] != choices(b["beam"]):
        raise ValueError("Baseline")
    return {
        "beam": [{k: p[k] for k in ("actions", "logp")} for p in b["beam"]],
        "picks": b["picks"],
    }


@torch.no_grad()
def run(features, data, serial, plain, prior, old, fit, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    nets, info = restore(fit, prior, cfg, x, first)
    verify_weights(nets["detached"][0], control(prior, cfg, plain, x, first)["plain"])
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
        beams = {
            m: search(net, block, 8)
            for m, (net, head) in nets.items()
            if m == "joint" or start == 0
        }
        for j in range(len(block)):
            i = start + j + 1
            f = out / f"case_{i:03d}.json"
            b = checked(old, before, i)
            original = subset(b["plain"])
            if start == 0 and original["beam"] != beams["detached"][j]:
                raise ValueError("Different Plain search")
            joint = {"beam": beams["joint"][j], "picks": choices(beams["joint"][j])}
            pair = {
                "plain": read_pair(*nets["detached"], block[j : j + 1], original),
                "joint": read_pair(*nets["joint"], block[j : j + 1], joint),
            }
            record_json(
                f,
                {
                    "source": stamp,
                    "rank": i,
                    "input": before[f.name],
                    "plain": original,
                    "joint": joint,
                    "pair": pair,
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

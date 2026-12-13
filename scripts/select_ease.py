"""Blind factorial of directional confidence and retained ease cap on frozen drafts."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import context, decode_rule
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_completed_pairs import ARMS
from draw_port_stream import checked
from metric_policy_factorial import restrict
from predict_completed_pairs import restore
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_completed_pairs import paired
from train_pair_readout import backbone
from train_part_aux import states

CUT = 0.9
POLICIES = {"gate": (True, 1.0), "half": (False, 0.5), "both": (True, 0.5)}


def transform(codes, confidence, gate, scale):
    out = []
    for code, p in zip(codes, confidence, strict=True):
        if code and code[0] == "ease":
            if not 0 <= p <= 1:
                raise ValueError("Invalid directional probability")
            out.append(0 if gate and p < CUT else ["ease", code[1], scale * code[2]])
        else:
            out.append(code)
    return out


def probabilities(net, head, img, b, codes):
    j = b["picks"]["mean"]
    if j is None:
        if codes:
            raise ValueError("Codes without sequence")
        return []
    t = b["beam"][j]["actions"]
    rows = torch.tensor([[k, *s[:3]] for k, s in zip(t, context(t), strict=True)])
    idx, _ = paired(t)
    scores = head(states(net, img, rows[None])[0, idx])
    if [decode_rule(v) for v in scores.tolist()] != codes:
        raise ValueError("Unreproducible declaration")
    return scores[:, :5].double().softmax(1).amax(1).tolist()


def variants(z, codes, confidence):
    if restrict(codes) != z["plans"]["program"]:
        raise ValueError("Different fallback")
    cache = {str(restrict(codes)): z["solutions"]["program"]}
    out = {}
    for m, args in POLICIES.items():
        plan = transform(codes, confidence, *args)
        if str(plan) not in cache:
            cache[str(plan)] = solve(z["free"], {"program": plan})["program"]
        out[m] = cache[str(plan)]
    return {"confidence": confidence, "solutions": out}


@torch.no_grad()
def run(features, data, serial, plain, prior, fit, pred, draw, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    part = "first" if first else "all"
    pm, pf = inputs(pred, part, "predict_completed_pairs")
    dm, df = inputs(draw, part, "draw_completed_pairs")
    _, x, cfg = backbone(features, data, serial, plain, "val")
    nets, info = restore(fit, prior, cfg, x, first)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(x) != 500
        or info["small"]
        or pm["fit"] != digest(fit / "done.json")
        or dm["pred"] != digest(pred / "all/done.json")
        or info["source"] != digest(plain / "done.json")
    ):
        raise ValueError("Wrong source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **pm["helpers"],
                **dm["helpers"],
                **signature(
                    (
                        "predict_completed_pairs",
                        "draw_completed_pairs",
                        "predict_receiver",
                        "train_pair_readout",
                        "train_completed_pairs",
                        "free_boundary_lengths",
                        "free_pair_readout",
                        "metric_policy_factorial",
                    )
                ),
            },
            "pred": dm["pred"],
            "draw": digest(draw / "protocol.json"),
            "cut": CUT,
            "policies": {k: list(v) for k, v in POLICIES.items()},
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        p = checked(pred, pf, i)
        d = checked(draw, df, i)
        if d["input"] != pf[f.name]:
            raise ValueError("Changed draft")
        arms = {}
        for m in ARMS:
            codes = p["pair"][m]
            conf = probabilities(
                *nets["joint" if m == "joint" else "detached"],
                x[i - 1 : i],
                p[m],
                codes,
            )
            arms[m] = variants(d["entries"][d["owners"][m]], codes, conf)
        record_json(
            f,
            {
                "rank": i,
                "input": [pf[f.name], df[f.name]],
                "source": stamp,
                "arms": arms,
            },
        )
        files[f.name] = digest(f)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "prior",
        "fit",
        "pred",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

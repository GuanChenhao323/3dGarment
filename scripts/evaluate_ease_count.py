"""Predict from the ease-count control on the same generated sequences without references."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_interval_program import readouts
from draw_live_address import selected
from draw_port_stream import checked
from grade_prevalence_control import ROOTS as OLD
from grade_prevalence_control import one, report
from predict_pair_readout import heads
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from train_ease_count import load, sources
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact


@torch.no_grad()
def predict(features, data, serial, plain, relations, trained, pred, draw, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    cls = heads(relations, plain, cfg)
    model = load(trained, cfg, plain, relations)
    _, a = inputs(pred, "all", "predict_completed_pairs")
    meta, b = inputs(draw, "all", "draw_interval_program")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["inputs"][0] != digest(pred / "all/done.json")
        or cfg["paired"] != meta["paired"]
        or len(x) != 500
    ):
        raise ValueError("Changed split")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "fit": digest(trained / "done.json"),
            "paired": cfg["paired"],
            "draw": digest(draw / "all/done.json"),
            "helpers": {
                **meta["helpers"],
                **sources(),
                **signature(("train_ease_count", "draw_interval_program")),
            },
        },
    )
    pilot = {} if first else inputs(out, "first", "evaluate_ease_count")[1]
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        src = checked(pred, a, i)
        prior = checked(draw, b, i)
        if prior["input"][0] != a[f]:
            raise ValueError("Changed path")
        rules, prob = [], []
        if prior["entries"]:
            tokens = selected(src["plain"])
            rules, prob = readouts(net, x[i - 1 : i], tokens, cls, {"count": model})[
                "count"
            ]
            if len(rules) != len(prior["entries"]["interval"]["rules"]):
                raise ValueError("Different address count")
        row = {"rank": i, "source": stamp, "input": b[f], "rules": rules, "prob": prob}
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Pilot changed")
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


ROOTS = (*OLD[:-1], "evaluate_ease_count")


def grade(paired, refs, roots, out, first):
    meta, h = zip(
        *(
            inputs(d, "first" if first and k == 4 else "all", n)
            for k, (d, n) in enumerate(zip(roots, ROOTS, strict=True))
        ),
        strict=True,
    )
    stamps = [digest(d / "protocol.json") for d in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or [meta[3]["inputs"][j] for j in (0, 2, 3)] != stamps[:3]
        or meta[3]["refs"] != digest(refs)
        or meta[4]["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Wrong split")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": stamps,
            "refs": meta[3]["refs"],
            "helpers": {
                **meta[3]["helpers"],
                **meta[4]["helpers"],
                **signature((*ROOTS[:-1], "grade_prevalence_control")),
            },
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "evaluate_ease_count")[1]
    seq = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        hh = [v[f] for v in h]
        records = [checked(p, v, i) for p, v in zip(roots, h, strict=True)]
        g, a, b = records[2:]
        if (
            b["input"] != a["input"][4]
            or [a["input"][j] for j in (0, 2, 3)] != hh[:3]
            or a["unseen"] != g["unseen"]
        ):
            raise ValueError("Unpaired input")
        row = {
            "rank": i,
            "source": stamp,
            "input": hh,
            "unseen": g["unseen"],
            "scores": one(ref, *records),
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Changed pilot")
        seq.append(row)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(seq, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(required=True)
    p = commands.add_parser("predict")
    p.set_defaults(fn=predict)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "trained",
        "pred",
        "draw",
        "out",
    ):
        p.add_argument(k, type=Path)
    g = commands.add_parser("grade")
    g.set_defaults(fn=grade)
    g.add_argument("paired", type=Path)
    g.add_argument("refs", type=Path)
    g.add_argument("roots", type=Path, nargs=len(ROOTS))
    g.add_argument("out", type=Path)
    for sub in (p, g):
        sub.add_argument("--first", action="store_true")
    args = vars(ap.parse_args())
    fn = args.pop("fn")
    fn(**args)

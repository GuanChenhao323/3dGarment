"""Read operations on supplied graphs without accessing reference declarations."""

import argparse
import json
from pathlib import Path

import torch
from audit_stitch_novelty import records
from paired_program_peers import archive
from predict_cycle_messages import METHODS
from predict_stitch_program import digest, read
from seam_fragments import signature
from stitch_topology import structure
from train_cycle_messages import ARMS, Model, decode, encode, load, pack, setup
from visual_gather_votes import PAIRING, features

from sewable.gen.train import target_of

PLAN = Path("docs/given-cycles.md")
FIT = "ecea2a8aeb3e8732d1396d3d8769ac6c394c7260e2e242ad69898d5dde43afe7"


def classify(logits, z):
    floor = logits.topk(2, dim=1).values[:, 1:]
    return {
        "commands": decode(logits, z),
        "shortlist": (logits >= floor).int().tolist(),
    }


def cohort(paired):
    path = paired / "geometry.val.jsonl"
    if (
        digest(paired / "paired.json") != PAIRING
        or digest(path) != read(paired / "paired.json")["val"]["geometry"]["sha256"]
    ):
        raise ValueError("Wrong development inputs")
    cases = list(records(path))
    if (
        len(cases) != 500
        or any(r["split"] != "val" for r in cases)
        or len({r["design_id"] for r in cases}) != 500
    ):
        raise ValueError("Unexpected validation split")
    return cases


@torch.no_grad()
def run(feat, paired, root, first):
    setup()
    load(paired, root)
    folder = root / "cycle_fit/all"
    if digest(folder / "done.json") != FIT:
        raise ValueError("Unrecognized fits")
    cases = cohort(paired)
    q = torch.from_numpy(features(feat)[1]).float()
    nets = {}
    for k in ARMS:
        net = Model()
        net.load_state_dict(
            torch.load(folder / (k + ".pt"), weights_only=True, map_location="cpu")
        )
        nets[k] = net.eval()
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "fit": FIT,
        "paired": PAIRING,
        "helpers": signature(
            (
                "train_cycle_messages",
                "predict_cycle_messages",
                "visual_gather_votes",
                "paired_program_peers",
                "audit_stitch_novelty",
                "stitch_topology",
            )
        ),
    }

    def one(i, name):
        r = cases[i - 1]
        graph = structure(json.loads(target_of(r)))
        batch = pack([encode(graph)])
        pred = {}
        for k in METHODS:
            a = "graph" if k == "shift" else k
            j = (i - 1 + 250) % 500 if k == "shift" else i - 1
            pred[k] = classify(*nets[a](q[j : j + 1], batch, a))
        return {"design": r["design_id"], "graph": graph, "pred": pred}

    out = root / "given_cycles"
    rows = archive(out, stamp, first, one)
    print(
        sum(len(r["graph"][1]) for r in rows),
        digest(out / ("first" if first else "all") / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("feat", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

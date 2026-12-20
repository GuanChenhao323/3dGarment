"""Predict commands on every frozen inventory proposal before reading its grade."""

import argparse
from pathlib import Path

import torch
from audit_realized_graphs import named
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from generate_inventory_plans import PLAN as MENU
from paired_program_peers import archive
from predict_stitch_program import digest
from seam_fragments import signature
from train_cycle_messages import ARMS, PLAN, Model, decode, encode, load, pack, setup
from visual_gather_votes import features

PROPOSALS = "6ca10f215373ef45a19d8624fa726a1c72e2253bfc971061134c9cad52274930"
METHODS = (*ARMS, "shift")


def split(values, counts):
    if len(values) != sum(counts):
        raise ValueError("Different prediction size")
    out = []
    start = 0
    for n in counts:
        out.append(values[start : start + n])
        start += n
    return out


def infer(nets, q, i, items):
    # Only cycle sizes and ordered links reach encode(). Slots identify endpoints.
    rows = [encode(data) for data in items]
    batch = pack(rows)
    counts = [len(data[1]) for data in items]
    predictions = {}
    for key in METHODS:
        arm = "graph" if key == "shift" else key
        rank = (i + 250) % 500 if key == "shift" else i
        x = q[rank].expand(len(rows), -1)
        logits, z = nets[arm](x, batch, arm)
        predictions[key] = split(decode(logits, z), counts)
    return predictions


@torch.no_grad()
def run(feat, paired, root, first):
    setup()
    src = root / "inventory_plans"
    meta, pf = inputs(src, "all", "generate_inventory_plans")
    fit = load(paired, root)
    if digest(src / "all/done.json") != PROPOSALS or meta["plan"] != digest(MENU):
        raise ValueError("Unsealed inputs")
    folder = root / "cycle_fit/all"
    if fit["seams"] != 301662:
        raise ValueError("Incorrect training examples")
    q = torch.from_numpy(features(feat)[1]).float()
    nets = {}
    for a in ARMS:
        net = Model()
        net.load_state_dict(
            torch.load(folder / (a + ".pt"), weights_only=True, map_location="cpu")
        )
        nets[a] = net.eval()
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "fit": digest(folder / "done.json"),
        "proposals": PROPOSALS,
        "helpers": signature(
            (
                "generate_inventory_plans",
                "audit_realized_graphs",
                "train_cycle_messages",
                "visual_gather_votes",
                "paired_program_peers",
                "score_anonymous_beam",
            )
        ),
    }

    def one(i, name):
        item = checked(src, pf, i)
        drawings = [
            named({"slots": v["slots"], "actions": v["actions"]}) for v in item["plans"]
        ]
        return {"input": pf[name], "commands": infer(nets, q, i - 1, drawings)}

    out = root / "cycle_predictions"
    rows = archive(out, stamp, first, one)
    print(
        sum(len(r["commands"]["graph"]) for r in rows),
        digest(out / ("first" if first else "all") / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("feat", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

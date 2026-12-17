"""Apply matched typed heads and their mode to the same autonomous Free drawings."""

import argparse
from pathlib import Path

import torch
from boundary_bundles import load
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_receiver import solve
from predict_stitch_program import digest, read
from seam_fragments import signature
from train_typed_links import Slots, backbone, protocol

from sewable.gen.stitch_program import compact

SOURCE = {
    "typed_draw": "plan_typed_links",
    "neutral_joint": "project_neutral_joint",
    "draw": "draw_conditional_links",
}
READERS = ("typed", "shuffled")


def transfer(d, old, rules, project=solve):
    if d["status"] != "ok":
        return {"rejection": d["status"]}
    cache = {compact(v): old["solutions"][k] for k, v in old["rules"].items()}
    missing = {}
    pending = set(cache)
    for k, v in rules.items():
        key = compact(v)
        if key not in pending:
            pending.add(key)
            missing[k] = v
    if missing:
        for k, v in project(d, missing).items():
            cache[compact(missing[k])] = v
    return {
        "rules": rules,
        "solutions": {k: cache[compact(v)] for k, v in rules.items()},
        "computed": len(missing),
    }


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCE.items()}
    a, b, _ = [m for m, f in src.values()]
    _, x, cfg = backbone(features, data, serial, plain, "val")
    folder = root / "typed_fit"
    fit = folder / "all"
    m = read(fit / "done.json")
    if not (
        protocol(data, plain, cfg) == read(folder / "protocol.json")
        and a["fit"] == digest(fit / "done.json")
        and a["paired"] == cfg["paired"]
        and a["plans"] == digest(root / "plans/all/done.json")
        and len(x) == 500
    ):
        raise ValueError("Source mismatch")
    _, keys, vocab = load(root.parent / "fit", data, plain, cfg, x)
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, vocab, strict=True)
    ]
    decoder = Decoder(keys, vocab)
    logits = {}
    for k in READERS:
        p = fit / (k + ".pt")
        if digest(p) != m["fits"][k]["hash"]:
            raise ValueError("Different checkpoint")
        net = Slots(x.size(1), [range(j) for j in m["width"]])
        net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
        net.eval()
        logits[k] = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature(tuple(SOURCE.values())),
        },
        "plan": digest(Path("docs/typed-transfer.md")),
        "sources": {k: digest(root / k / "all/done.json") for k in src},
        "paired": a["paired"],
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        filename = f"case_{i:03d}.json"
        sig = {k: f[filename] for k, (_, f) in src.items()}
        row, old, draw = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            row["input"] == old["input"]["plans"] == draw["input"]
            and old["input"]["draw"] == sig["draw"]
        ):
            raise ValueError("Wrong plan")
        d = draw["drawings"][draw["owners"]["joint"]]["free"]["drawing"]
        v = row["plans"]["joint"]
        rules = {}
        same = {}
        for k, z in logits.items():
            result = attach(decoder, v, m["bank"], z[i - 1])
            if d["status"] == "ok" and d["geometry"]["stitches"] != result["stitches"]:
                raise ValueError("Changed stitches")
            prev = row["plans"][k]
            same[k] = int(prev.get("picks") == v["picks"])
            if same[k] and any(
                prev[j] != result[j]
                for j in ("mode", "operations", "slots", "stitches", "actions")
            ):
                raise ValueError("Operation replay failed")
            rules[k] = result["operations"]
            if rules.setdefault("mode", result["mode"]) != result["mode"]:
                raise ValueError("Different training mode")
        rows.append({"rank": i, "input": sig, "same": same, **transfer(d, old, rules)})
        if i % 50 == 0:
            print(i, flush=True)
    seal(root / "typed_transfer", meta, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

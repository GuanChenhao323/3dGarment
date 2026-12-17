"""Exchange intact predicted sewing programs only within identical generated plans."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from anonymous_pattern import plan
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_stitch_program import digest
from repeat_typed_draw import restore
from repeat_typed_fit import SEEDS
from seam_fragments import signature
from train_typed_links import SEED, backbone
from transfer_typed_links import SOURCE, transfer

from sewable.gen.stitch_program import compact

RUNS = (SEED, *SEEDS)
ORIGINAL = "289d0b811536ea6c540fbef363c0c77b175b100f79cfe3ac9012c7fb2dfc5e80"
ARCHIVE = {**SOURCE, "typed_transfer": "transfer_typed_links"}


def donors(items):
    programs = {}
    lookup = {}
    first = items[0][1]
    for i, v, rules in items:
        if i in lookup or any(
            v[k] != first[k] for k in ("picks", "actions", "stitches")
        ):
            raise ValueError("Different structural choices")
        if len(rules) != len(RUNS) or any(len(t) != len(v["stitches"]) for t in rules):
            raise ValueError("Truncated program")
        lookup[i] = [programs.setdefault(compact(t), str(len(programs))) for t in rules]
    return {
        lookup[i][j]: r for i, _, rules in items for j, r in enumerate(rules)
    }, lookup


def combine(old, original):
    return {
        k: {**old[k], **{"old_" + m: v for m, v in original[k].items()}}
        for k in ("rules", "solutions")
    }


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    paths = {k: inputs(root / k, "all", s) for k, s in ARCHIVE.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in paths}
    pred = paths["typed_transfer"][0]
    if not (
        hashes["typed_transfer"] == ORIGINAL
        and pred["paired"] == cfg["paired"]
        and len(x) == 500
        and all(hashes[k] == v for k, v in pred["sources"].items())
    ):
        raise ValueError("Different generator")
    decoder, bank, scores, stamp = restore(root, data, plain, cfg, x)
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **pred["helpers"],
            **stamp["helpers"],
            **signature(
                (
                    *ARCHIVE.values(),
                    "repeat_typed_draw",
                    "repeat_typed_fit",
                    "anonymous_pattern",
                    "marginal_draw",
                    "predict_receiver",
                )
            ),
        },
        "sources": hashes,
        "paired": cfg["paired"],
        "runs": list(RUNS),
        "repeat": digest(root / "typed_repeats/all/done.json"),
        "plan": digest(Path("docs/program-exchange.md")),
    }
    groups = defaultdict(list)
    keys = {}
    for i in range(1, 501):
        raw = checked(root / "typed_draw", paths["typed_draw"][1], i)
        old = checked(root / "typed_transfer", paths["typed_transfer"][1], i)
        if old["input"]["typed_draw"] != paths["typed_draw"][1][f"case_{i:03d}.json"]:
            raise ValueError("Wrong draw")
        v = raw["plans"]["joint"].copy()
        v["stitches"] = plan(v["actions"])[1]
        rules = [old["rules"]["typed"]]
        for seed in SEEDS:
            more = attach(decoder, v, bank, scores[seed, "typed"][0][i - 1])
            if (
                more["mode"] != old["rules"]["mode"]
                or more["stitches"] != v["stitches"]
            ):
                raise ValueError("Wrong mode or address")
            rules.append(more["operations"])
        keys[i] = tuple(v["picks"])
        groups[keys[i]].append((i, v, rules))
    if len(groups) != 316 or sum(len(g) > 1 for g in groups.values()) != 64:
        raise ValueError("Changed population")
    cache = {k: donors(g) for k, g in groups.items()}
    rows = []
    count = 0
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in paths.items()}
        base, old, draw, prior = [
            checked(root / k, f, i) for k, (_, f) in paths.items()
        ]
        d = draw["drawings"][draw["owners"]["joint"]]["free"]["drawing"]
        if not (
            d["status"] == "ok"
            and all(sig[k] == v for k, v in prior["input"].items())
            and d["geometry"]["stitches"] == plan(base["plans"]["joint"]["actions"])[1]
        ):
            raise ValueError("Changed drawing or initial status")
        rules, lookup = cache[keys[i]]
        result = transfer(d, combine(old, prior), rules)
        if result["solutions"][lookup[i][0]] != prior["solutions"]["typed"]:
            raise ValueError("First projection changed")
        rows.append({"rank": i, "input": sig, "donors": lookup, **result})
        count += result["computed"]
        if i % 50 == 0:
            print("projected", i, count, flush=True)
    seal(root / "program_exchange", meta, rows, first)
    print(len(rows), "recipients", count, "new solves")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

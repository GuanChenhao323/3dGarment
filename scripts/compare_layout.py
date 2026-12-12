"""Compare structures after sealing all three arms. No label enters the proposal path."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diagnose_slots import evaluate_layout, pair_graph, truth
from panel_slots import ARMS
from predict_stitch_program import digest, read, record_json
from score_slots import inputs
from summarize_visual_mates import write
from train_layout import boundaries


def verify(pred, baseline):
    cfg, old = [read(p / "protocol.json") for p in (pred, baseline)]
    done = read(pred / "done.json")
    if (
        any(cfg[k] != old[k] for k in ("pilot", "training", "paired", "source"))
        or cfg["code"] != digest(Path(__file__).with_name("predict_layout.py"))
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in cfg["helpers"].items()
        )
        or done["source"] != digest(pred / "protocol.json")
        or set(done["files"]) != set(read(baseline / "done.json")["files"])
        or any(digest(pred / k) != v for k, v in done["files"].items())
    ):
        raise ValueError("Changed predictions")


def compare(rows):
    table = []
    for support in ("total", "seen", "unseen"):
        part = [
            r
            for r in rows
            if support == "total" or r["unseen"] == int(support == "unseen")
        ]
        if not part:
            continue
        for a in ARMS:
            for mode in ("image", "greedy"):
                t = [r[a][mode] for r in part]
                s = {k: sum(r[k] for r in t) for k in t[0]}
                for k in ("ordered", "exact"):
                    diff = [r[a][mode][k] - r[a]["image"][k] for r in part]
                    s[k + "_gain"] = diff.count(1)
                    s[k + "_loss"] = diff.count(-1)
                table.append(dict(support=support, n=len(part), arm=a, mode=mode, **s))
    return table


def run(paired, refs, data, baseline, pred, out, first):
    torch.set_num_threads(1)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases, keys, unseen = inputs(paired, refs, baseline)
    verify(pred, baseline)
    src = read(data / "protocol.json")
    if (
        src["paired"] != digest(paired / "paired.json")
        or src["pilot"] != read(pred / "protocol.json")["pilot"]
        or digest(data / "shapes.npz") != src["files"]["shapes.npz"]
    ):
        raise ValueError("Wrong training source")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        train = {tuple(x[x > 0].tolist()) for x in boundaries(f["steps"], f["offsets"])}
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "baseline": digest(baseline / "done.json"),
            "pred": digest(pred / "done.json"),
            "refs": digest(refs),
            "data": digest(data / "protocol.json"),
            "helpers": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "score_slots",
                    "diagnose_slots",
                    "stitch_topology",
                    "train_layout",
                )
            },
        },
    )
    rows = []
    for i, c in enumerate(cases[:8] if first else cases, 1):
        target, pairs = truth(json.loads(c["geometry_text"]))
        known = pair_graph(target, pairs, True), pair_graph(target, pairs)
        row = {"rank": i, "unseen": unseen[i - 1]}
        name = f"case_{i:03d}.json"
        plan = None
        for a in ARMS:
            row[a] = {}
            original = read(baseline / a / name)
            for mode, root in (("image", baseline), ("greedy", pred)):
                obj = original if mode == "image" else read(root / a / name)
                d = obj["draw"]
                if (
                    d["rank"] != i
                    or obj["rules"]["rank"] != i
                    or obj["rules"]["status"] != d["status"]
                ):
                    raise ValueError("Crossed predictions")
                v = d["sizes"]
                if mode == "greedy":
                    if plan is not None and v != plan:
                        raise ValueError("Different plans")
                    plan = v
                    if v == original["draw"]["sizes"] and obj != original:
                        raise ValueError("Different heads")
                s = evaluate_layout(
                    v, d.get("pairs", []), target, known, d["status"] == "ok"
                )
                s["novel_plan"] = int(tuple(v) not in train)
                s["ordered_novel"] = s["ordered"] * s["novel_plan"]
                s["novel_target"] = int(tuple(target) not in train)
                s["novel_graph"] = int(
                    s["valid"] and pair_graph(v, d["pairs"]) not in keys
                )
                row[a][mode] = s
        record_json(out / name, row)
        rows.append(row)
    stats = compare(rows)
    write(out / ("first.csv" if first else "summary.csv"), stats)
    print("complete", len(rows), len(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "data", "baseline", "pred", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

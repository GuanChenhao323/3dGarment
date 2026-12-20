"""Resume the sealed pilot's unchanged search with a digest per completed image."""

import argparse
import os
import tempfile
import time
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_edge_budgets import hidden
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from propose_bundle_graphs import Search
from propose_option_ratio import PLANS, SPEC, propose

FIRST = "3ab442ddb20d4442c3433992f1bba76701b5c24504f71daf38a818580e38d0b8"


def save(path, row):
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        stage = Path(folder) / path.name
        record_json(stage, row)
        if path.exists():
            if digest(stage) != digest(path):
                raise ValueError("Inconsistent interrupted record")
        else:
            os.link(stage, path)


@torch.no_grad()
def run(features, data, serial, plain, root):
    private(root)
    out = root / "option_ratio"
    p = root / "edge_budget_plans"
    stamp, pilot = inputs(out, "first", "propose_option_ratio")
    a, files = inputs(p, "all", "rank_edge_budgets")
    net, keys, vocab, x, cfg, _ = hidden(features, data, serial, plain, root, "val")
    if not (
        digest(out / "first/done.json") == FIRST
        and digest(p / "all/done.json") == PLANS == stamp["plans"]
        and digest(SPEC) == stamp["spec"]
        and a["paired"] == cfg["paired"] == stamp["paired"]
        and len(pilot) == len(PILOT)
    ):
        raise ValueError("Interrupted study changed")
    progress = out / "progress"
    progress.mkdir(exist_ok=True)
    spec = digest(out / "protocol.json")
    record_json(
        progress / "source.json", {"spec": spec, "code": digest(Path(__file__))}
    )
    s = Search(keys, vocab)
    logits = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()
    rows = []
    for i in range(1, 501):
        key = f"case_{i:03d}.json"
        path = out / key
        receipt = progress / (key + ".sha256")
        if i in PILOT:
            r = checked(out, pilot, i)
        elif receipt.exists():
            r = checked(out, {key: receipt.read_text().strip()}, i)
        else:
            print("start", i, time.strftime("%FT%T"), flush=True)
            plans = propose(s, logits[i - 1], checked(p, files, i))
            r = {"rank": i, "input": files[key], "plans": plans, "source": spec}
            save(path, r)
            with receipt.open("x") as f:
                f.write(digest(path))
        if r["input"] != files[key] or r.pop("source") != spec:
            raise ValueError("Image mismatch")
        rows.append(r)
    seal(out, stamp, rows, False)
    print("completed", digest(out / "all/done.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))

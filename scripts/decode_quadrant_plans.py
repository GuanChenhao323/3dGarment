"""Seal blind regional plans, local rankings and scores before checking targets."""

import argparse
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import load
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_quadrant_plans import ARMS, FIT, Slots, backbone, regions, transform

MIXED = "ba255856330d6335df1b80054a2685f8ede2519a518cbff4db827e2049031ec1"
METHODS = ("mixed", *ARMS)


def evidence(dec, z, plan):
    options = []
    for a, b in zip(dec.offsets[:-1], dec.offsets[1:], strict=True):
        options.append(np.argsort(-z[a:b], kind="stable")[:2].tolist())
    if "actions" in plan:
        ids = dec.offsets[:-1] + np.array(plan["picks"])
        cost = sum(
            float(z[a + r[0]]) - float(z[j])
            for a, r, j in zip(dec.offsets[:-1], options, ids, strict=True)
        )
        if plan["mismatch"] or abs(plan["regret"] - cost) > 1e-5:
            raise ValueError("Changed optimum")
    return options


@torch.no_grad()
def run(features, data, serial, plain, tower, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = root / "quadrant_fit"
    m = read(folder / "protocol.json")
    fit = read(folder / "all/done.json")
    prev, idx = inputs(root / "plans", "all", "plan_conditional_links")
    _, x, cfg = backbone(features, data, serial, plain, "val")
    if not (
        len(x) == 500
        and m["code"] == digest(Path(__file__).with_name("train_quadrant_plans.py"))
        and m["helpers"] == signature(m["helpers"])
        and m["plan"] == digest(Path("docs/quadrant-plans.md"))
        and m["features"] == digest(features / "protocol.json")
        and m["tower"] == digest(tower / "done.json")
        and m["fit"] == prev["fit"] == FIT
        and m["paired"] == prev["paired"] == cfg["paired"]
        and fit["source"] == digest(folder / "protocol.json")
        and fit["basis"] == digest(folder / "all/basis.npz")
        and fit["orders"] == cfg["orders"]
        and fit["n"] == 10000
        and digest(root / "plans/all/done.json") == MIXED
    ):
        raise ValueError("Stale source")
    net, keys, vocab = load(root.parent / "fit", data, plain, cfg, x)
    if list(map(tuple, fit["keys"])) != keys or fit["vocab"] != vocab:
        raise ValueError("Menu drift")
    dec = Decoder(keys, vocab)
    raw = regions(tower, features, "val", 500)
    logits = {"mixed": torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy()}
    with np.load(folder / "all/basis.npz", allow_pickle=False) as basis:
        for k in ARMS:
            path = folder / "all" / f"{k}.pt"
            if digest(path) != fit["fits"][k]["weights"]:
                raise ValueError("Wrong weights")
            s = torch.load(path, map_location="cpu", weights_only=True)
            model = Slots(1440, vocab)
            model.load_state_dict(s["net"])
            a = ((transform(raw, basis, k) - s["mean"]) / s["std"]).clamp(-5, 5)
            logits[k] = torch.cat(
                [model.eval().net(a[:112]), model.net(a[112:])]
            ).numpy()
    out = root / "quadrant_plans"
    out.mkdir(exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "helpers": {
            **prev["helpers"],
            **m["helpers"],
            **signature(
                (
                    "plan_conditional_links",
                    "decode_boundary_bundles",
                    "train_quadrant_plans",
                )
            ),
        },
        "plan": m["plan"],
        "mixed": MIXED,
        "fit": digest(folder / "all/done.json"),
        "paired": m["paired"],
    }
    record_json(out / "protocol.json", meta)
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    files = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        prior = checked(root / "plans", idx, i)["plans"]["joint"]
        row = {
            "rank": i,
            "input": idx[name],
            "source": h,
            "plans": {},
            "options": {},
            "logits": {},
        }
        for k in METHODS:
            z = logits[k][i - 1]
            plan = prior if k == "mixed" else dec.decode(z)["joint"]
            row["plans"][k] = plan
            row["options"][k] = evidence(dec, z, plan)
            row["logits"][k] = z.tolist()
        if pilot and i in PILOT and row != checked(out, pilot, i):
            raise ValueError("Pilot changed")
        record_json(out / name, row)
        files[name] = digest(out / name)
        if i % 50 == 0:
            print("decoded", i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "tower", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

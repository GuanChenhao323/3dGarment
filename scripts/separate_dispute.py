"""Retain Separate on agreements and reuse the archived bisector on disputed sites."""

import argparse
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from draw_cone import (
    construct,
    encode,
    links,
    redraw,
    sizes,
    topology,
    trajectory,
)
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature
from train_pair_readout import backbone

FILES = {
    "site_choice": "site_choice",
    "draw": "draw_conditional_links",
    "plans": "plan_conditional_links",
}
CHOICE = "714a5c8004eb694c004bd102ce609a25a8f2dc5129c3b4858f5d55bfc3f13319"


def cross(separate, bisector, votes):
    disputed = {i for i, _, _ in votes}
    if len(disputed) != len(votes) or not disputed.issubset(range(len(separate))):
        raise ValueError("Bad dispute set")
    return [
        y if j in disputed else x
        for j, (x, y) in enumerate(zip(separate, bisector, strict=True))
    ]


def generate(net, image, t, b, old):
    prev = {
        k: old["entries"][old["owners"][k]] for k in ("separate", "bisector", "no_ease")
    }
    goal = cross(prev["separate"]["goal"], prev["bisector"]["goal"], old["votes"])
    for k, item in prev.items():
        if item["goal"] == goal:
            return {"reuse": k, **item}
    entry = b["drawings"][b["owners"]["joint"]]
    draft = entry["free"]
    d = draft["drawing"]
    if d["status"] != "ok":
        raise ValueError("Missing original")
    # Rebuild the original pre-closure vectors exactly as in draw_cone.generate.
    _, k, field = encode(net, image, trajectory(t)[None], torch.tensor([len(t)]))
    idx, nxt, _, _, _, mask = links(t)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack((a, nxt[a]), 1)]
    kind = k[0].argmax(1)
    controls = 60 * field[0, a, 2:6].sinh()
    base = torch.tensor(draft["start"])
    vec = torch.tensor(draft["vectors"])
    before = torch.tensor(draft["before"])
    top = topology(sizes(t), edges, len(base))

    def draw(goal):
        xy = construct(vec, base, edges, kind[a], controls, goal, top)
        return redraw(
            d["geometry"], t, kind.tolist(), field[0], mask, (xy / 120).asinh()
        )

    if draw(before) != d:
        raise ValueError("Changed Free")

    if draw(torch.tensor(prev["separate"]["goal"])) != prev["separate"]["drawing"]:
        raise ValueError("Changed Separate")
    return {"reuse": "computed", "goal": goal, "drawing": draw(torch.tensor(goal))}


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m = src["site_choice"][0]
    if not (
        len(x) == 500
        and h["site_choice"] == CHOICE
        and all(h[k] == m["sources"][k] for k in ("draw", "plans"))
        and cfg["paired"] == m["paired"]
    ):
        raise ValueError("Source drift")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(Path("docs/separate-dispute.md")),
        "sources": h,
        "paired": m["paired"],
        "helpers": {**m["helpers"], **signature(FILES.values())},
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        old, b, p = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if (
            old["input"]["draw"] != sig["draw"]
            or old["input"]["plans"] != b["input"]
            or b["input"] != sig["plans"]
        ):
            raise ValueError("Wrong image")
        r = generate(net, x[i - 1 : i], p["plans"]["joint"]["actions"], b, old)
        rows.append({"rank": i, "input": sig, **r})
        if i % 50 == 0:
            print("constructed", i, flush=True)
    seal(root / "separate_dispute", stamp, rows, first)
    print("sealed", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

"""Allocate edge lengths on the declared ray or ease cone before closing contours."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_closed_lengths import factors
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_anonymous import trajectory
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from predict_stitch_vertex import redraw
from seam_fragments import signature
from train_closed_lengths import project
from train_pair_readout import backbone, encode
from train_panel_vectors import construct, sizes, topology
from train_stitch_vertex import links

from sewable.gen.stitch_program import compact, expand

ARMS = (
    "separate",
    "equal",
    "categorical",
    "interval",
    "erase",
    "ease_count",
    "measured",
)
INPUTS = {
    "draw": "draw_conditional_links",
    "plans": "plan_conditional_links",
    "neutral_joint": "project_neutral_joint",
}


def targets(before, rules, erase=False):
    if (
        before.shape != (len(rules), 2)
        or not torch.isfinite(before).all()
        or (before < 0).any()
    ):
        raise ValueError("Invalid lengths")
    ray = factors([v if v and v[0] == "gather" else 0 for v in rules]).to(before)
    goal = project(before, ray)
    for i, rule in enumerate(rules):
        if not rule or rule[0] == "gather":
            continue
        kind, j, c = rule
        if kind != "ease" or j not in (0, 1) or not 0 <= c <= 0.5:
            raise ValueError("Invalid ease")
        if erase:
            continue
        d, r = before[i, j], before[i, 1 - j]
        if d < r:
            continue
        if d <= (1 + c) * r:
            goal[i] = before[i]
        else:
            u = (d * (1 + c) + r) / (1 + (1 + c) ** 2)
            goal[i, j] = (1 + c) * u
            goal[i, 1 - j] = u
    return goal


def generate(net, image, t, b, policies):
    entry = b["drawings"][b["owners"]["joint"]]
    old = entry["entries"]["separate"]
    draft = entry["free"]
    d = draft["drawing"]
    if d["status"] != "ok" or old["rules"] != policies["separate"]:
        raise ValueError("Frozen Free parent changed")
    _, k, v = encode(net, image, trajectory(t)[None], torch.tensor([len(t)]))
    idx, nxt, _, _, _, mask = links(t)
    a = idx[:, :2].flatten()
    edges = (mask.long().cumsum(0) - 1)[torch.stack((a, nxt[a]), 1)]
    kind = k[0].argmax(1)
    controls = 60 * v[0, a, 2:6].sinh()
    base = torch.tensor(draft["start"])
    vec = torch.tensor(draft["vectors"])
    before = torch.tensor(draft["before"])
    top = topology(sizes(t), edges, len(base))

    def draw(goal):
        xy = construct(vec, base, edges, kind[a], controls, goal, top)
        return redraw(d["geometry"], t, kind.tolist(), v[0], mask, (xy / 120).asinh())

    if draw(before) != d:
        raise ValueError("Changed Free")
    owners = {}
    entries = {}
    cache = {}
    for m in ARMS:
        codes = policies["interval" if m == "erase" else m]
        expand(d["geometry"], codes)
        goal = targets(before, codes, m == "erase")
        key = compact([goal.tolist(), codes])
        if key not in cache:
            drawing = draw(goal)
            sol = (
                solve(drawing, {"independent": codes})["independent"]
                if drawing["status"] == "ok"
                else {"status": "generation_rejected"}
            )
            item = {"rules": codes, "drawing": drawing, "solution": sol}
            if m == "separate" and item != old:
                raise ValueError("Changed Separate closure")
            entries[m] = {**item, "goal": goal.tolist()}
            cache[key] = m
        owners[m] = cache[key]
    return {"entries": entries, "owners": owners}


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    src = {k: inputs(root / k, "all", v) for k, v in INPUTS.items()}
    meta = src["neutral_joint"][0]
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    if (
        len(x) != 500
        or cfg["paired"] != meta["paired"]
        or any(hashes[k] != meta["sources"][k] for k in ("draw", "plans"))
    ):
        raise ValueError("Changed split")
    out = root / "cone_draw"
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/cone-allocation.md")),
        "sources": hashes,
        "paired": cfg["paired"],
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    *INPUTS.values(),
                    "train_panel_vectors",
                    "predict_stitch_vertex",
                    "train_closed_lengths",
                    "draw_closed_lengths",
                    "predict_receiver",
                )
            ),
        },
    }
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        b, p, u = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if b["input"] != sig["plans"] or any(
            u["input"][k] != sig[k] for k in ("draw", "plans")
        ):
            raise ValueError("Unpaired")
        res = generate(net, x[i - 1 : i], p["plans"]["joint"]["actions"], b, u["rules"])
        rows.append({"rank": i, "input": sig, **res})
        if i % 25 == 0:
            print("drawn", i, flush=True)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    saved = {}
    for row in rows:
        i = row["rank"]
        name = f"case_{i:03d}.json"
        row["source"] = digest(out / "protocol.json")
        row = json.loads(compact(row))
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

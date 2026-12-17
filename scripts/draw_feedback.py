"""Feed predicted seam errors back into free contour construction once."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_cone import INPUTS as BASE
from draw_cone import targets
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_anonymous import trajectory
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from predict_stitch_vertex import redraw
from seam_fragments import signature
from train_closed_lengths import measure
from train_pair_readout import backbone, encode
from train_panel_vectors import construct, sizes, topology
from train_stitch_vertex import links

from sewable.gen.stitch_program import compact, expand

ARMS = ("feedback", "full", "uniform", "count", "plain")
INPUTS = {**BASE, "cone_draw": "draw_cone"}


def compensate(goal, actual, rules, full=False):
    expected = goal if full else targets(actual, rules)
    return (goal + (expected - actual)).clamp_min(0.1)


def generate(net, image, t, b, policies, original):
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

    def draw(xy):
        return redraw(d["geometry"], t, kind.tolist(), v[0], mask, (xy / 120).asinh())

    def close(goal):
        return construct(vec, base, edges, kind[a], controls, goal, top)

    if draw(close(before)) != d:
        raise ValueError("Changed Free")
    owners = {}
    entries = {}
    cache = {}
    preliminary = {}
    advice = {}
    for m, source in zip(
        ARMS, ("interval", "interval", "equal", "ease_count", "separate"), strict=True
    ):
        codes = policies[source]
        expand(d["geometry"], codes)
        start = targets(before, codes, True)
        startkey = compact(start.tolist())
        if startkey not in preliminary:
            shape = close(start)
            preliminary[startkey] = (shape, measure(shape, edges, kind[a], controls))
        shape, actual = preliminary[startkey]
        if m == "feedback":
            control = original["entries"][original["owners"]["erase"]]
            if (
                start.tolist() != control["goal"]
                or codes != control["rules"]
                or draw(shape) != control["drawing"]
            ):
                raise ValueError("Erase replay failed")
        goal = compensate(start, actual, codes, m == "full")
        advice[m] = {"start": start.tolist(), "actual": actual.tolist()}
        key = compact([goal.tolist(), codes])
        if key not in cache:
            drawing = draw(close(goal))
            sol = (
                solve(drawing, {"independent": codes})["independent"]
                if drawing["status"] == "ok"
                else {"status": "generation_rejected"}
            )
            item = {"rules": codes, "drawing": drawing, "solution": sol}
            entries[m] = {**item, "goal": goal.tolist()}
            cache[key] = m
        owners[m] = cache[key]
    return {"entries": entries, "owners": owners, "advice": advice}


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
    out = root / "feedback_draw"
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/closure-feedback.md")),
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
        b, p, u, original = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if (
            any(sig[k] != v for k, v in original["input"].items())
            or b["input"] != sig["plans"]
            or any(u["input"][k] != sig[k] for k in ("draw", "plans"))
        ):
            raise ValueError("Unpaired")
        res = generate(
            net, x[i - 1 : i], p["plans"]["joint"]["actions"], b, u["rules"], original
        )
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

"""Construct matched outlines under early and late bundle-specific instructions."""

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
    solve,
    targets,
    topology,
    trajectory,
)
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "draw": "draw_conditional_links",
    "plans": "plan_conditional_links",
    "cone_draw": "draw_cone",
    "typed_transfer": "transfer_typed_links",
}
CONE = "9d0dea22e45940378bef4eb439dc9622c7d17f0c2764914427ce56ddddf22919"
TYPED = "289d0b811536ea6c540fbef363c0c77b175b100f79cfe3ac9012c7fb2dfc5e80"
TIMING = ("early", "no_ease", "equal_start", "separate_start")
ARMS = ("separate", "equal", *TIMING, "mode")


def policy(before, rules, baseline):
    typed = rules["typed"]
    mode = rules["mode"]
    return {
        "early": (targets(before, typed), typed),
        "no_ease": (targets(before, typed, True), typed),
        "equal_start": (targets(before, baseline["equal"]["rules"]), typed),
        "separate_start": (targets(before, baseline["separate"]["rules"]), typed),
        "mode": (targets(before, mode), mode),
    }


def execute(d, rules):
    return (
        solve(d, {"independent": rules})["independent"]
        if d["status"] == "ok"
        else {"status": "generation_rejected"}
    )


def generate(net, image, t, b, c, rules):
    entry = b["drawings"][b["owners"]["joint"]]
    draft = entry["free"]
    d = draft["drawing"]
    if d["status"] != "ok":
        raise ValueError("Missing original")
    # Rebuild the original pre-closure vectors exactly as in draw_cone.generate.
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

    baseline = {k: c["entries"][c["owners"][k]] for k in ("separate", "equal")}
    if any(
        v != baseline["separate"][k] for k, v in entry["entries"]["separate"].items()
    ):
        raise ValueError("Changed Separate")
    cache = {}
    drawings = {}
    for prev in c["entries"].values():
        key = compact([prev["drawing"], prev["rules"]])
        cache[key] = prev["solution"]
    for k, item in baseline.items():
        goal = targets(before, item["rules"])
        if goal.tolist() != item["goal"] or draw(goal) != item["drawing"]:
            raise ValueError("Changed initial outline")
        drawings[compact(goal.tolist())] = item["drawing"]
    entries = {}
    owners = {}
    used = {}
    computed = 0

    def add(k, item):
        key = compact(item)
        owner = used.setdefault(key, k)
        owners[k] = owner
        if k == owner:
            entries[k] = item

    for k, item in baseline.items():
        add(k, item)
    for k, (goal, codes) in policy(before, rules, baseline).items():
        expand(d["geometry"], codes)
        h = compact(goal.tolist())
        if h not in drawings:
            drawings[h] = draw(goal)
        drawing = drawings[h]
        key = compact([drawing, codes])
        if key not in cache:
            cache[key] = execute(drawing, codes)
            computed += 1
        add(
            k,
            {
                "rules": codes,
                "drawing": drawing,
                "goal": goal.tolist(),
                "solution": cache[key],
            },
        )
    return {"entries": entries, "owners": owners, "computed": computed}


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    a, b = src["cone_draw"][0], src["typed_transfer"][0]
    if not (
        hashes["cone_draw"] == CONE
        and hashes["typed_transfer"] == TYPED
        and hashes["draw"] == a["sources"]["draw"] == b["sources"]["draw"]
        and hashes["plans"] == a["sources"]["plans"]
        and len(x) == 500
        and cfg["paired"] == a["paired"] == b["paired"]
    ):
        raise ValueError("Changed source")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **b["helpers"],
            **signature(tuple(SOURCES.values())),
        },
        "sources": hashes,
        "paired": cfg["paired"],
        "plan": digest(Path("docs/typed-construction.md")),
    }
    rows = []
    out = root / "typed_construction"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        raw, plan, old, typed = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            sig["draw"] == old["input"]["draw"] == typed["input"]["draw"]
            and sig["plans"] == old["input"]["plans"] == raw["input"]
            and old["input"]["neutral_joint"] == typed["input"]["neutral_joint"]
        ):
            raise ValueError("Mismatched image")
        result = generate(
            net,
            x[i - 1 : i],
            plan["plans"]["joint"]["actions"],
            raw,
            old,
            typed["rules"],
        )
        rows.append({"rank": i, "input": sig, **result})
        if i % 25 == 0:
            print("drawn", i, flush=True)
    seal(out, meta, rows, first)
    print("additional solves", sum(v["computed"] for v in rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

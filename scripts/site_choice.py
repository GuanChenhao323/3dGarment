"""Resolve gather membership disputes on generated plans without reference access."""

import argparse
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from draw_cone import (
    construct,
    encode,
    factors,
    links,
    project,
    redraw,
    sizes,
    targets,
    topology,
    trajectory,
)
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact

FILES = {
    "typed_construction": "draw_typed_construction",
    "draw": "draw_conditional_links",
    "plans": "plan_conditional_links",
}
STAMP = "596de98cf8bb8c85801eefacaffb2acc2915738a46c0a62e1089c95f3c0c90e8"
ARMS = ("no_ease", "separate", "union", "intersection", "nearest", "bisector")


def site(r):
    return bool(r and r[0] == "gather")


def choices(before, typed, separate):
    base = targets(before, typed, True)
    other = targets(before, separate)
    dispute = [
        j
        for j, (u, v) in enumerate(zip(typed, separate, strict=True))
        if site(u) != site(v)
    ]
    both = [
        u if site(u) else (v if site(v) else 0)
        for u, v in zip(typed, separate, strict=True)
    ]
    ray = factors(both).to(before)
    equal = torch.ones_like(ray)
    with_g = project(before, ray)
    without = project(before, equal)
    middle = project(before, ray / ray.norm(dim=1, keepdim=True) + equal / (2**0.5))
    choose = (before - with_g).square().sum(1) < (before - without).square().sum(1)
    goals = {"no_ease": base, "separate": other}
    votes = []
    for j in dispute:
        votes.append([j, int(site(typed[j])), int(choose[j])])
    for key, v in (
        ("union", with_g),
        ("intersection", without),
        ("nearest", torch.where(choose[:, None], with_g, without)),
        ("bisector", middle),
    ):
        z = base.clone()
        z[dispute] = v[dispute]
        goals[key] = z
    return goals, votes


def generate(net, image, t, b, old):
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

    prev = {k: old["entries"][old["owners"][k]] for k in ARMS[:2]}
    goals, votes = choices(before, *[v["rules"] for v in prev.values()])
    owners = {}
    entries = {}
    seen = {}
    for name, goal in goals.items():
        v = goal.tolist()
        owner = seen.setdefault(compact(v), name)
        owners[name] = owner
        if owner == name:
            entries[name] = {"goal": v, "drawing": draw(goal)}
        if name in prev and any(prev[name][k] != u for k, u in entries[owner].items()):
            raise ValueError("Baseline drift")
    return {"votes": votes, "entries": entries, "owners": owners}


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m = src["typed_construction"][0]
    if not (
        len(x) == 500
        and h["typed_construction"] == STAMP
        and all(h[k] == m["sources"][k] for k in ("draw", "plans"))
        and cfg["paired"] == m["paired"]
    ):
        raise ValueError("Source drift")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(Path("docs/site-choice.md")),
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
    seal(root / "site_choice", stamp, rows, first)
    print("sealed", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

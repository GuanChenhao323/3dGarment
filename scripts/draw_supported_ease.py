"""Assign a supported part of each predicted ease interval before closing panels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import train_rows
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from draw_typed_construction import (
    construct,
    encode,
    execute,
    links,
    redraw,
    sizes,
    topology,
    trajectory,
)
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_typed_links import Decoder, attach, named_keys
from predict_stitch_program import digest, read
from read_bundle_roles import emit
from seam_fragments import signature
from train_amount_selector import collect
from train_typed_links import Slots, backbone, protocol

from sewable.gen.stitch_program import compact

ENDPOINT = "596de98cf8bb8c85801eefacaffb2acc2915738a46c0a62e1089c95f3c0c90e8"
SOURCES = {
    "typed_construction": "draw_typed_construction",
    "draw": "draw_conditional_links",
    "plans": "plan_conditional_links",
    "typed_draw": "plan_typed_links",
}
ARMS = ("supported", "role", "frequency", "uniform")


def limit(equal, donor, receiver, caps):
    # D(t)-R(t) = t (D1-R1). Solve t (D1-R1) <= c R(t).
    caps = np.asarray(caps, float)
    if not (
        equal > 0 and donor >= receiver > 0 and np.all((0 <= caps) & (caps <= 0.5))
    ):
        raise ValueError("Invalid lengths or allowance")
    denom = donor - receiver + caps * (equal - receiver)
    fraction = np.ones_like(caps)
    np.divide(caps * equal, denom, out=fraction, where=denom > 0)
    return np.minimum(fraction, 1.0)


def supported(values, weights):
    if (
        len(values) != len(weights)
        or not np.isclose(sum(weights), 1.0, atol=1e-10, rtol=0)
        or min(weights) < 0
    ):
        raise ValueError("Invalid distribution")
    order = np.argsort(-np.array(values), kind="stable")
    mass = np.cumsum(np.array(weights)[order])
    return float(np.array(values)[order[np.searchsorted(mass, 0.9 - 1e-12)]])


def distributions(data, paired, cfg, bank):
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Unsealed training data")
    keys, vocab, y, offsets = train_rows(data, paired, cfg, 10000)
    with np.load(data / "shapes.npz", allow_pickle=False) as a:
        cases = collect(
            keys,
            vocab,
            y.numpy(),
            offsets,
            a["steps"],
            a["values"],
            np.load(data / "program.npy", allow_pickle=False),
        )
    lookup = {}
    for h, entries in enumerate(bank):
        for j, (types, means, n) in enumerate(entries):
            for t, c in enumerate(types):
                if c not in (1, 2):
                    continue
                raw = cases[h, tuple(types), t]
                logs = [x[1] for x in raw]
                if len(logs) != n or np.median(logs) != means[t]:
                    raise ValueError("Training declaration mismatch")
                lookup[h, j, t] = np.array([emit((c, x), 0)[2] for x in logs])
    return Decoder(keys, vocab), lookup


def bindings(dec, plan):
    masks = {}
    seams = {}
    ref = {}
    for k, opts, h, j in zip(
        dec.keys, dec.vocab, dec.offsets[:-1], plan["picks"], strict=True
    ):
        if not j:
            continue
        if len(k) == 1:
            masks[k] = opts[j]
        else:
            seams[k] = opts[j]
            for t, (a, b, _) in enumerate(opts[j]):
                ref[k[0], k[1], a, b] = (int(h + j), t)
    return [
        ref[u, v, a, b] for u, v, _, a, b in named_keys(masks, seams, plan["stitches"])
    ]


def select(entry, logits, bank, starts, indices, lookup):
    f = np.array(entry["early"]["goal"], float)
    e = np.array(entry["no_ease"]["goal"], float)
    codes = entry["early"]["rules"]
    n = len(codes)
    weights = {k: np.zeros(n) for k in ARMS}
    amounts = np.zeros(n)
    info = {}
    for i, (code, (h, t)) in enumerate(zip(codes, indices, strict=True)):
        if np.array_equal(f[i], e[i]):
            continue
        if not code or code[0] != "ease" or e[i, 0] != e[i, 1]:
            raise ValueError("Wrong intervention")
        side = code[1]
        d, r = f[i, side], f[i, 1 - side]
        if d < r:
            raise ValueError("Negative excess")
        amounts[i] = d - r
        z = logits[starts[h] : starts[h + 1]].astype(float)
        prob = np.exp(z - z.max())
        prob /= prob.sum()
        total = sum(row[2] for row in bank[h])
        hits = []
        mass = []
        prior = []
        p = 0.0
        for j, (types, _, num) in enumerate(bank[h]):
            if types[t] == side + 1:
                p += prob[j]
                hits.extend(limit(e[i, 0], d, r, lookup[h, j, t]))
                mass.extend([prob[j] / num] * num)
                prior.extend([1.0 / total] * num)
            else:
                hits.append(0.0)
                mass.append(prob[j])
                prior.append(num / total)
        weights["role"][i] = int(p >= 0.9 - 1e-12)
        weights["supported"][i] = supported(hits, mass)
        weights["frequency"][i] = supported(hits, prior)
        info[str(i)] = {"p": float(p), "address": [h, t]}
    budget = weights["supported"] @ amounts
    scale = float(budget / amounts.sum()) if amounts.sum() > 0 else 0.0
    weights["uniform"][:] = min(1.0, scale)
    goals = {}
    for k, w in weights.items():
        goal = (e + w[:, None] * (f - e)).astype(np.float32)
        goals[k] = torch.from_numpy(goal)
        for key, value in info.items():
            value[k] = float(w[int(key)])
    active = amounts > 0

    def total_goal(k):
        a = goals[k].double().numpy()[active]
        return float(abs(a[:, 0] - a[:, 1]).sum())

    if abs(total_goal("uniform") - total_goal("supported")) > 0.001:
        raise ValueError("Different cloth budget")
    return goals, info, float(budget)


def generate(net, image, t, b, entry, goals):
    source = b["drawings"][b["owners"]["joint"]]
    draft = source["free"]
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

    drawings = {}
    solutions = {}
    for item in entry.values():
        old = item["drawing"]
        if draw(torch.tensor(item["goal"])) != old:
            raise ValueError("Changed endpoint")
        drawings[compact(item["goal"])] = old
        solutions[compact(old)] = item["solution"]
    entries = {}
    owners = {}
    known = {}
    count = 0
    rules = entry["early"]["rules"]
    for k, goal in goals.items():
        key = compact(goal.tolist())
        if key not in drawings:
            drawings[key] = draw(goal)
        drawing = drawings[key]
        h = compact(drawing)
        if h not in solutions:
            solutions[h] = execute(drawing, rules)
            count += 1
        owner = known.setdefault(key, k)
        owners[k] = owner
        if owner == k:
            entries[k] = {
                "drawing": drawing,
                "goal": goal.tolist(),
                "rules": rules,
                "solution": solutions[h],
            }
    return {"entries": entries, "owners": owners, "computed": count}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    fit = root / "typed_fit/all"
    m = read(fit / "done.json")
    a = src["typed_construction"][0]
    if not (
        hashes["typed_construction"] == ENDPOINT
        and all(a["sources"][k] == hashes[k] for k in ("draw", "plans"))
        and cfg["paired"] == a["paired"] == digest(paired / "paired.json")
        and protocol(data, plain, cfg) == read(fit.parent / "protocol.json")
        and src["typed_draw"][0]["fit"] == digest(fit / "done.json")
        and m["fits"]["typed"]["hash"] == digest(fit / "typed.pt")
    ):
        raise ValueError("Changed fit")
    dec, lookup = distributions(data, paired, cfg, m["bank"])
    model = Slots(x.size(1), [range(w) for w in m["width"]])
    model.load_state_dict(
        torch.load(fit / "typed.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    z = torch.cat([model.net(x[:112]), model.net(x[112:])]).numpy()
    starts = np.cumsum([0] + [max(len(v), 1) for v in m["bank"]])
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "train_amount_selector",
                    "train_typed_links",
                    "boundary_bundles",
                    "read_bundle_roles",
                )
            ),
        },
        "plan": digest(Path("docs/supported-ease.md")),
        "sources": hashes,
        "paired": a["paired"],
        "fit": digest(fit / "done.json"),
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        p, b, base, _ = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            p["input"]["draw"] == sig["draw"]
            and b["input"] == p["input"]["plans"] == sig["plans"]
        ):
            raise ValueError("Unpaired start")
        entry = {k: p["entries"][p["owners"][k]] for k in ("early", "no_ease")}
        plan = attach(dec, base["plans"]["joint"], m["bank"], z[i - 1])
        if not (
            plan["operations"] == entry["early"]["rules"] == entry["no_ease"]["rules"]
            and plan["stitches"] == entry["early"]["drawing"]["geometry"]["stitches"]
        ):
            raise ValueError("Wrong prediction")
        goals, info, budget = select(
            entry, z[i - 1], m["bank"], starts, bindings(dec, plan), lookup
        )
        result = generate(net, x[i - 1 : i], plan["actions"], b, entry, goals)
        rows.append(
            {"rank": i, "input": sig, "fractions": info, "budget": budget, **result}
        )
        if i % 50 == 0:
            print("allocated", i, flush=True)
    seal(root / "supported_ease", meta, rows, first)
    print("additional solves", sum(r["computed"] for r in rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

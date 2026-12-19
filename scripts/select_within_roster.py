"""Select compatible drawings using within-panel-set image contrasts."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from audit_bundle_counts import DRAW, vocabulary
from boundary_bundles import train_rows
from bundle_covers import FIT
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_cover_votes import materialize
from predict_stitch_program import digest, read
from scipy.linalg import solve
from seam_fragments import signature
from train_panel_rebalance import ORIGINAL
from train_typed_links import Slots, backbone

from sewable.gen.stitch_program import compact

SPEC = Path("docs/within-roster.md")
MENU = "ba6f4083088deb2a018acbad412b33c5b75f475c1f3fff45d39dd3a64cc6683a"
ARMS = ("prior", "shuffle", "pooled", "within")


def categories(keys, vocab):
    lookup = {}
    for g, (k, choices) in enumerate(zip(keys, vocab, strict=True)):
        if len(k) == 2:
            lookup[g] = {j: 0 for j in sorted({len(v) for v in choices})}
    i = 0
    for values in lookup.values():
        for count in values:
            values[count] = i
            i += 1
    return lookup


def encode_training(keys, vocab, ids, lookup):
    panels = [i for i, k in enumerate(keys) if len(k) == 1]
    names = ids[:, panels] != 0
    values = np.zeros((len(ids), sum(map(len, lookup.values()))), dtype=float)
    for g, m in lookup.items():
        cols = np.array([m[len(z)] for z in vocab[g]])
        values[np.arange(len(ids)), cols[ids[:, g]]] = 1
    if not (values.sum(1) == len(lookup)).all():
        raise ValueError("Lost training labels")
    return names, values


def center_groups(names, x, y):
    groups, index, n = np.unique(names, axis=0, return_inverse=True, return_counts=True)
    index = index.reshape(-1)

    def means(z):
        out = np.zeros((len(n), z.shape[1]), dtype=float)
        np.add.at(out, index, z)
        return out / n[:, None]

    mx, my = means(x), means(y)
    a, b = x - mx[index], y - my[index]
    rng = np.random.default_rng(1212)
    perm = np.arange(len(index))
    for ix in np.split(np.argsort(index, kind="stable"), n.cumsum()[:-1]):
        perm[ix] = rng.permutation(ix)
    if not np.array_equal(index, index[perm]) or not np.array_equal(
        np.sort(perm), np.arange(len(x))
    ):
        raise ValueError("Invalid shuffle")
    varying = (my > 0) & (my < 1)
    return (
        a,
        b,
        perm,
        (groups, n, mx, my),
        {
            "rosters": len(n),
            "singletons": int((n == 1).sum()),
            "varying_sets": int(varying.any(1).sum()),
            "varying_rows": int(n[varying.any(1)].sum()),
            "varying_options": int(varying.any(0).sum()),
            "shuffled_labels": int((y != y[perm]).any(1).sum()),
            "options": y.shape[1],
        },
    )


def train(names, x, y):
    a, b, perm, centers, stats = center_groups(names, x, y)
    penalty = float(np.square(a).sum() / a.shape[1])
    if not penalty > 0:
        raise ValueError("No within variation")

    def ridge(f, t):
        gram = f.T @ f
        gram.flat[:: len(gram) + 1] += penalty
        rhs = f.T @ t
        w = solve(gram, rhs, assume_a="pos")
        if not np.allclose(gram @ w, rhs, rtol=1e-8, atol=1e-7):
            raise ValueError("Regression failed")
        return w

    w, placebo = np.split(ridge(a, np.column_stack((b, b[perm]))), 2, axis=1)
    pooled = ridge(x - x.mean(0), y - y.mean(0))
    return (
        centers,
        {"within": w, "shuffle": placebo, "pooled": pooled},
        dict(stats, penalty=penalty),
    )


def scores(names, x, centers, weights):
    groups, n, mx, my = centers
    distance = (groups != names).sum(1)
    close = distance == distance.min()
    prior = np.average(my[close], axis=0, weights=n[close])
    delta = x - np.average(mx[close], axis=0, weights=n[close])
    pred = {"prior": prior, **{k: prior + delta @ w for k, w in weights.items()}}
    if not np.isfinite(list(pred.values())).all():
        raise ValueError("Invalid scores")
    return int(distance.min()), int(n[close].sum()), pred


def select(row, lookup, vocab, pred):
    base = tuple(row["plans"]["original"]["picks"])
    table = row["search"]["open"]
    bank = {}
    for e in table["menu"]:
        ids = list(base)
        for g, t in e["moves"]:
            if not (
                0 <= g < len(base)
                and 0 <= t < len(vocab[g])
                and ids[g] == base[g]
                and t != base[g]
            ):
                raise ValueError("Invalid move")
            ids[g] = t
        p = tuple(ids)
        v = tuple(m[len(vocab[g][p[g]])] for g, m in lookup.items())
        key = (e["cost"], p != base, p)
        if v not in bank or key < bank[v]:
            bank[v] = key
    orig = tuple(m[len(vocab[g][base[g]])] for g, m in lookup.items())
    if bank[orig] != (0, False, base) or len(bank) != table["graphs"]:
        raise ValueError("Different menu")

    def best(z):
        def rank(k):
            return (
                -math.fsum(z[j] - z[i] for i, j in zip(orig, k, strict=True)),
                bank[k],
            )

        return bank[min(bank, key=rank)][2]

    return {k: best(z) for k, z in pred.items()}


@torch.no_grad()
def run(features, data, serial, plain, root, paired, first, replay):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    src = root / "panel_rebalance_draw"
    meta, files = inputs(src, "all", "plan_panel_rebalance")
    model_path = root / "panel_rebalance_fit/all"
    fit = read(model_path / "done.json")
    f = model_path / "typed.pt"
    spec = root / "typed_fit/all/done.json"
    if not (
        len(x) == 500
        and digest(spec) == ORIGINAL
        and digest(src / "all/done.json") == DRAW
        and digest(model_path / "done.json") == meta["fit"] == FIT
        and cfg["paired"] == meta["paired"]
        and fit["fits"]["typed"]["hash"] == digest(f)
    ):
        raise ValueError("Changed upstream")
    m = read(spec)
    dec = Decoder(*vocabulary(m))
    model = Slots(x.size(1), [range(j) for j in m["width"]])
    model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
    model.eval()
    raw = torch.cat([model.net(x[:112]), model.net(x[112:])])
    ms = root / "cover_votes"
    mm, idx = inputs(ms, "all", "plan_cover_votes")
    _, xt, ct = backbone(features, data, serial, plain, "train")
    if not (
        ct == cfg
        and digest(ms / "all/done.json") == MENU
        and mm["paired"] == cfg["paired"]
        and xt.shape == (10000, 1440)
    ):
        raise ValueError("Changed training bank or menus")
    keys, vocab, y, _ = train_rows(data, paired, cfg, 10000)
    if compact([keys, vocab]) != compact([dec.keys, dec.vocab]):
        raise ValueError("Changed options")
    ids = y.numpy() - dec.offsets[:-1]
    lookup = categories(keys, vocab)
    names, labels = encode_training(keys, vocab, ids, lookup)
    centers, weights, stats = train(names, xt.numpy().astype(float), labels)
    print(stats, flush=True)
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(SPEC),
        "paired": cfg["paired"],
        "menu": MENU,
        "training": stats,
        "helpers": {
            **mm["helpers"],
            **signature(
                (
                    "plan_cover_votes",
                    "marginal_draw",
                    "boundary_bundles",
                    "train_pair_readout",
                )
            ),
        },
    }
    rows = []
    panels = [k[0] for k in keys if len(k) == 1]
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        r = checked(ms, idx, i)
        v = r["plans"]["original"]
        if r["input"] != files[name]:
            raise ValueError("Mismatched image")
        slots = set(v["slots"])
        roster = np.array([k in slots for k in panels])
        distance, support, pred = scores(roster, x[i - 1].numpy(), centers, weights)
        chosen = select(r, lookup, vocab, pred)
        plans = {}
        for k, q in {"original": v["picks"], **chosen}.items():
            plan = materialize(dec, q, m["bank"], raw[i - 1].numpy())
            if (
                plan["slots"] != v["slots"]
                or k == "original"
                and any(compact(t) != compact(v[j]) for j, t in plan.items())
            ):
                raise ValueError("Changed control")
            plans[k] = plan
        rows.append(
            json.loads(
                compact(
                    {
                        "rank": i,
                        "input": idx[name],
                        "plans": plans,
                        "distance": distance,
                        "support": support,
                        "pred": {k: t.tolist() for k, t in pred.items()},
                    }
                )
            )
        )
    out = root / "within_roster"
    if not replay:
        seal(out, stamp, rows, first)
    part = "first" if first else "all"
    a, files = inputs(out, part, Path(__file__).stem)
    if a != stamp or any(
        checked(out, files, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Changed prediction")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "replay"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

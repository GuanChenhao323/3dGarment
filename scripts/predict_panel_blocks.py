"""Blind panel-block prediction with matched random blocks and self-only control."""

import argparse
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_typed_links import attach
from predict_masked_plans import hints
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from scipy.optimize import Bounds, LinearConstraint, milp
from seam_fragments import signature
from train_masked_plans import Completion, backbone, pool, protocol

PLAN = Path("docs/panel-blocks.md")
PARENT = "ba7ff86377b34e185c27fb37afc060b2a192211147b9716ed12035ac54536b0e"
METHODS = ("block", "random", "self")


def blocks(keys, picks, shown, rank):
    centers = [k[0] for k in keys if len(k) == 1]
    incident = np.array([[p in k for k in keys] for p in centers], bool)
    strata = defaultdict(list)
    for i, (k, j, v) in enumerate(zip(keys, picks, shown, strict=True)):
        if len(k) == 2:
            strata[k[0] == k[1], bool(j), bool(v)].append(i)
    rng = np.random.Generator(np.random.PCG64([1212, rank]))
    other = incident.copy()
    for key, idx in sorted(strata.items()):
        other[:, idx] = incident[:, rng.permutation(idx)]
        if not np.array_equal(other[:, idx].sum(1), incident[:, idx].sum(1)):
            raise ValueError("Changed stratum size")
    if not np.array_equal(other.sum(0), incident.sum(0)) or np.any(
        incident.sum(0) == 0
    ):
        raise ValueError("Missing or different votes")
    return {"block": incident, "random": other, "self": np.eye(len(keys), dtype=bool)}


def consensus(net, x, labels, shown, targets):
    # Every target is absent from every vote contributing to its scores.
    visible = torch.from_numpy(shown[None, :] & ~targets)
    z = net(
        x.expand(len(targets), -1),
        torch.from_numpy(labels).expand(len(targets), -1),
        visible,
    )
    votes = torch.from_numpy(targets)[:, net.group]
    return (votes * z).sum(0) / votes.sum(0)


def replay(d, bank, v, raw, merged):
    if "actions" not in v:
        return
    ids = d.offsets[:-1] + v["picks"]
    f, b = d.costs(merged)
    result = d.unpack(ids, f, b)
    if (
        result["actions"] != v["actions"]
        or abs(result["fine"] - v["regret"]) > 1e-5
        or attach(d, v, bank, raw) != v
    ):
        raise ValueError("Different previous objective or operations")


def optimize(d, base, score):
    fine, broad = d.costs(score)
    ids = d.offsets[:-1] + base["picks"]
    cap = d.unpack(ids, fine, broad)["fine"]
    keep = np.flatnonzero(fine <= cap + 1e-6)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        result = milp(
            fine[keep],
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(d.A[:, keep], d.lo, d.hi),
            options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
        )
    if not result.success:
        if result.status == 1:
            return {"failure": "node_limit"}
        raise ValueError("Incumbent lost: " + result.message)
    choices = keep[np.flatnonzero(np.rint(result.x))]
    if abs(fine[choices].sum() - result.fun) > 1e-5 or result.fun > cap + 1e-5:
        raise ValueError("Wrong cover cost")
    try:
        v = d.unpack(choices, fine, broad)
    except ValueError as exc:
        if str(exc) == "Constraint mismatch":
            raise
        return {"failure": str(exc)}
    return {**v, "bound": cap}


def predict(model, x, decoder, bank, parent, cases, ranks):
    raw = model(x)
    merged = pool(raw, parent, len(bank))
    norms = pool(raw, model.group, len(decoder.keys))
    starts = np.searchsorted(parent.numpy(), np.arange(len(bank) + 1))
    labels = np.zeros(tuple(norms.shape), np.int64)
    shown = np.zeros_like(labels, dtype=bool)
    for i, r in enumerate(cases):
        base = r["initial"]
        if "actions" not in base:
            continue
        replay(decoder, bank, base, raw[i].numpy(), merged[i].numpy())
        off = decoder.offsets[:-1]
        labels[i], shown[i] = hints(
            off + base["picks"],
            off,
            starts,
            raw[i].numpy(),
            merged[i].numpy(),
            norms[i].numpy(),
            False,
        )
        if np.where(shown[i], labels[i], -1).tolist() != r["hints"]:
            raise ValueError("Hint drift")
    mask = torch.from_numpy(shown)
    prev = torch.where(
        mask[:, model.group], raw, model(x, torch.from_numpy(labels), mask)
    )
    scores = pool(prev, parent, len(bank))
    for i, (r, rank) in enumerate(zip(cases, ranks, strict=True)):
        base = r["initial"]
        if "actions" not in base:
            yield {"plans": dict.fromkeys(METHODS, base), "moved": 0, "difference": 0.0}
            continue
        replay(decoder, bank, r["revised"], prev[i].numpy(), scores[i].numpy())
        groups = blocks(decoder.keys, base["picks"], shown[i], rank)
        z = torch.stack(
            [consensus(model, x[i], labels[i], shown[i], groups[k]) for k in METHODS]
        )
        pooled = pool(z, parent, len(bank))
        plans = {}
        for j, k in enumerate(METHODS):
            v = optimize(decoder, base, pooled[j].numpy())
            plans[k] = attach(decoder, v, bank, z[j].numpy())
        yield {
            "plans": plans,
            "labels": labels[i].tolist(),
            "shown": shown[i].tolist(),
            "targets": {
                k: np.packbits(v, axis=1).tobytes().hex()
                for k, v in groups.items()
                if k != "self"
            },
            "scores": z.numpy().astype("<f4").tobytes().hex(),
            "moved": int(np.count_nonzero(groups["block"] != groups["random"]) // 2),
            "difference": float(torch.max(torch.abs(z[0] - z[1]))),
        }


@torch.no_grad()
def run(features, data, serial, plain, root, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    base, files = inputs(root / "masked_draw", "all", "predict_masked_plans")
    fit = root / "masked_fit"
    src = fit / "all"
    m = read(src / "done.json")
    old = root / "typed_fit/all/done.json"
    if (
        protocol(data, plain, cfg) != read(fit / "protocol.json")
        or m["source"] != digest(fit / "protocol.json")
        or m["n"] != 10000
        or len(x) != 500
        or m["orders"] != cfg["orders"]
        or base["paired"] != cfg["paired"]
        or base["fit"] != digest(src / "done.json")
        or digest(root / "masked_draw/all/done.json") != PARENT
    ):
        raise ValueError("Different study")
    previous = read(old)
    if any(previous[k] != m[k] for k in ("keys", "vocab", "width", "bank", "parent")):
        raise ValueError("Vocabulary mismatch")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in choices]
        for k, choices in zip(keys, m["vocab"], strict=True)
    ]
    decoder = Search(keys, vocab)
    parent = torch.tensor(m["parent"])

    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "helpers": signature(
            (
                "train_masked_plans",
                "predict_masked_plans",
                "plan_typed_links",
                "train_typed_links",
                "train_aligned_quotas",
                "decode_boundary_bundles",
                "propose_bundle_graphs",
                "boundary_bundles",
                "read_bundle_roles",
                "marginal_draw",
                "train_pair_readout",
            )
        ),
        "paired": cfg["paired"],
        "parent": PARENT,
        "fit": base["fit"],
        "methods": list(METHODS),
    }
    model = Completion(x.size(1), m["width"])
    path = src / "typed.pt"
    if digest(path) != m["fits"]["typed"]["hash"] or not np.array_equal(
        decoder.groups[parent.numpy()], model.group.numpy()
    ):
        raise ValueError("Changed classifier")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    ranks = PILOT if first else range(1, 501)
    rows = []
    for j in range(0, len(ranks), 8):
        sub = ranks[j : j + 8]
        cases = [checked(root / "masked_draw", files, i)["runs"]["typed"] for i in sub]
        values = predict(
            model, x[np.array(sub) - 1], decoder, m["bank"], parent, cases, sub
        )
        for i, value in zip(sub, values, strict=True):
            rows.append({"rank": i, "input": files[f"case_{i:03d}.json"], **value})
        if len(rows) % 80 == 0:
            print(len(rows), flush=True)
    out = root / "panel_block_draw"
    part = "first" if first else "all"
    if not published:
        seal(out, stamp, rows, first)
    saved, idx = inputs(out, part, Path(__file__).stem)
    if saved != stamp or any(
        checked(out, idx, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different predictions")
    print(digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

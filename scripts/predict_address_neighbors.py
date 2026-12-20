"""Condition directed command votes on the predicted address set and frozen image."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_edge_budgets import hidden, protocol
from fit_stitch_address_table import addresses, swap, vote
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from prepare_anonymous import declaration
from rank_seam_probability import PLANS
from seam_fragments import signature

from sewable.gen.train import target_of

SPEC = Path("docs/address-neighborhood.md")
CHOICE = "51deaf0d5ea05b94aed10648af5be3c7ea5e3845e77a35ee552afdae52152861"
MODES = ("vote", "context", "image", "sum", "shift")
PLANNERS = ("joint", "procedure")


def neighbors(sim, labels, k=25):
    if sim.shape != labels.shape or not len(sim) or not np.isfinite(sim).all():
        raise ValueError("Invalid neighbors")
    if len(sim) <= k:
        return int(np.bincount(labels).argmax())
    threshold = np.partition(sim, -k)[-k]
    strict = sim > threshold
    tied = sim == threshold
    # Multiply by the tie count to keep all comparisons integral.
    hist = np.bincount(labels[strict], minlength=5) * tied.sum()
    hist += np.bincount(labels[tied], minlength=5) * (k - strict.sum())
    return int(hist.argmax())


def bank(paired):
    data = defaultdict(list)
    sizes = []
    for i, row in enumerate(records(paired / "program.train.jsonl")):
        if row["split"] != "train":
            raise ValueError("Split")
        obj = json.loads(target_of(row))
        rows = list(addresses(obj))
        sizes.append(len(rows))
        if len({r[1][0] for r in rows}) != len(rows):
            raise ValueError("Duplicate address")
        for (side, keys, rev, tie), op in zip(rows, obj["relations"], strict=True):
            c, z, _ = declaration(op)
            for j, key in enumerate(keys):
                if j == 2 and tie:
                    continue
                flip = side ^ (rev if j == 2 else 0)
                data[j, key].append((i, swap(c) if flip else c, z))
    if len(sizes) != 10000 or sum(sizes) != 301662:
        raise ValueError("Study size")
    grouped = {}
    for key, b in data.items():
        ids, labels, _ = zip(*b, strict=True)
        vals = defaultdict(list)
        for _, cls, v in b:
            vals[cls].append((cls, v))
        grouped[key] = (
            np.array(ids),
            np.array(labels),
            {cls: vote(v)[1] for cls, v in vals.items()},
        )
    return grouped, np.array(sizes)


def emit(c, flip, amount):
    if not c:
        return 0
    return ["ease" if c < 3 else "gather", ((c - 1) % 2) ^ flip, amount[c]]


def predict(candidate, data, sizes, image, shift):
    panels = [
        {"name": k, "edges": [None] * len(v["mask"])}
        for k, v in candidate["budgets"].items()
    ]
    rows = list(addresses({"panels": panels, "stitches": candidate["links"]}))
    shared = np.zeros_like(sizes)
    for _, keys, _, _ in rows:
        if (0, keys[0]) in data:
            shared[data[0, keys[0]][0]] += 1
    jaccard = shared / (sizes + len(rows) - shared)
    result = {k: [] for k in MODES}
    for side, keys, rev, tie in rows:
        for j, key in enumerate(keys):
            if (j, key) in data and (j != 2 or not tie):
                ids, labels, amount = data[j, key]
                flip = side ^ (rev if j == 2 else 0)
                mode = int(np.bincount(labels).argmax())
                codes = [mode] * 5
                if len(amount) > 1 and len(ids) > 25:
                    a, b = jaccard[ids], image[ids]
                    codes[1:] = [
                        neighbors(dist, labels)
                        for dist in (a, b, a + b, a + shift[ids])
                    ]
                for m, c in zip(MODES, codes, strict=True):
                    result[m].append(emit(c, flip, amount))
                break
        else:
            for m in MODES:
                result[m].append(0)
    if result["vote"] != candidate["codes"]["procedure"]:
        raise ValueError("Vote replay")
    return result


def unit(h):
    norms = np.linalg.norm(h, axis=1, keepdims=True)
    if np.min(norms) <= 0:
        raise ValueError("Zero feature")
    return h / norms


def run(features, data, serial, plain, paired, root):
    private(root)
    p = root / "edge_budget_plans"
    s = root / "seam_probability"
    a, af = inputs(p, "all", "rank_edge_budgets")
    b, bf = inputs(s, "all", "rank_seam_probability")
    _, _, _, _, cfg, h = hidden(features, data, serial, plain, root, "train")
    _, _, _, _, val, x = hidden(features, data, serial, plain, root, "val")
    if not (
        digest(p / "all/done.json") == PLANS
        and digest(s / "all/done.json") == CHOICE
        and b["plans"] == PLANS
        and protocol(data, paired, cfg) == read(root / "edge_budget_fit/protocol.json")
        and val["paired"] == a["paired"] == cfg["paired"]
        and digest(paired / "program.train.jsonl")
        == read(paired / "paired.json")["train"]["program"]["sha256"]
    ):
        raise ValueError("Study drift")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "spec": digest(SPEC),
        "plans": PLANS,
        "choice": CHOICE,
        "paired": cfg["paired"],
        "helpers": {
            **b["helpers"],
            **signature(
                (
                    "prepare_anonymous",
                    "rank_seam_probability",
                    "fit_stitch_address_table",
                    "fit_edge_budgets",
                )
            ),
        },
    }
    sim = unit(x) @ unit(h).T
    training, sizes = bank(paired)
    out = root / "address_neighbors"
    for first in (True, False):
        rows = []
        for i in PILOT if first else range(1, 501):
            key = f"case_{i:03d}.json"
            r = checked(p, af, i)
            choice = checked(s, bf, i)
            if choice["input"] != af[key]:
                raise ValueError("Mismatched plan")
            picks = {k: choice["pick"][k] for k in PLANNERS}
            ops = {
                str(j): predict(
                    r["candidates"][j], training, sizes, sim[i - 1], sim[i % 500]
                )
                for j in sorted(set(picks.values()))
            }
            rows.append(
                {"rank": i, "input": [af[key], bf[key]], "pick": picks, "codes": ops}
            )
        seal(out, stamp, rows, first)
        print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))

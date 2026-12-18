"""Guide exact-cover planning with local agreement of two generated drawings."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import encode, load
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from paired_endpoint import DEVELOPMENT, locked
from plan_conditional_links import PILOT, private
from plan_presence_mass import PLANS, active_names
from predict_stitch_program import digest
from project_stitch_addresses import answers
from propose_bundle_graphs import FIT, Search
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from train_pair_readout import backbone

PLAN = Path("docs/local-draft-guidance.md")
ARMS = ("joint", "local", "counts", "program", "shift")


def draft(text, arm):
    try:
        parse_output(text, arm)
        obj = json.loads(text)
        obj["panels"].sort(key=lambda p: p["name"])
        return encode(obj)
    except ERRORS:
        return {}


def canonical(k, v, coarse=False):
    if not v:
        return ()
    if coarse:
        return (1 if len(k) == 1 else len(v),)
    if len(k) == 1:
        return tuple(v)
    return tuple(sorted((a, b, f % 2) for a, b, f in v))


def ballots(left, right, coarse=False):
    return {
        k: canonical(k, v, coarse)
        for k, v in left.items()
        if k in right
        and v
        and canonical(k, v, coarse) == canonical(k, right[k], coarse)
    }


def index(dec, coarse):
    result = defaultdict(list)
    for j, k in enumerate(dec.keys):
        for t, v in enumerate(dec.vocab[j]):
            if v:
                result[k, canonical(k, v, coarse)].append(int(dec.offsets[j] + t))
    return result


def support(votes, idx):
    cols = []
    missing = 0
    for item in votes.items():
        ids = idx.get(item)
        if ids:
            cols.extend(ids)
        else:
            missing += 1
    return cols, missing


def apply(dec, z, base, cols, count, missing):
    ids = np.asarray(base["picks"]) + dec.offsets[:-1]
    hit = np.zeros(len(z), dtype=bool)
    hit[cols] = True
    before = int(hit[ids].sum())
    w = z + math.log(2) * hit
    selected = base if before == count - missing else dec.decode(w)["joint"]
    fine, broad = dec.costs(w)
    local = [
        int(np.argmax(w[a:b]))
        for a, b in zip(dec.offsets[:-1], dec.offsets[1:], strict=True)
    ]
    after = 0
    if "actions" in selected:
        picks = np.asarray(selected["picks"]) + dec.offsets[:-1]
        replay = dec.unpack(picks, fine, broad)
        after = int(hit[picks].sum())
        if (
            replay["actions"] != selected["actions"]
            or replay["fine"] > fine[ids].sum() + 1e-5
            or not before <= after <= count - missing
        ):
            raise ValueError("Inconsistent optimum")
        selected = {**selected, "regret": round(replay["fine"], 7)}
    return {
        "plan": selected,
        "selected": active_names(dec.keys, selected["picks"])
        if "actions" in selected
        else [],
        "local": active_names(dec.keys, local),
        "votes": count,
        "missing": missing,
        "before": before,
        "after": after,
    }


def predict(i, z, base, dec, indices, draw):
    fine, broad = dec.costs(z)
    ids = np.array(base["picks"]) + dec.offsets[:-1]
    replay = dec.unpack(ids, fine, broad)
    if (
        base["actions"] != replay["actions"]
        or abs(replay["fine"] - base["regret"]) > 1e-5
    ):
        raise ValueError("Baseline drift")
    if i in PILOT and dec.decode(z)["joint"]["actions"] != base["actions"]:
        raise ValueError("Pilot drift")
    g, p = draw[i - 1]
    hints = {
        "joint": {},
        "local": ballots(g, p),
        "counts": ballots(g, p, True),
        "program": ballots(p, p),
        "shift": ballots(*draw[i % 500]),
    }
    out = {}
    for k, b in hints.items():
        cols, missing = support(b, indices[k == "counts"])
        out[k] = apply(dec, z, base, cols, len(b), missing)
    if out["joint"]["plan"] != base:
        raise ValueError("Joint changed")
    return out


@torch.no_grad()
def run(features, data, serial, plain, root, val, paired, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fit = root.parent / "fit"
    src = root / "plans"
    m, f = inputs(src, "all", "plan_conditional_links")
    locked(val / "graded.json", DEVELOPMENT)
    paired8 = val.parent / "paired"
    cases, texts, _ = answers(paired8, val, False)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    if not (
        m["fit"] == FIT == digest(fit / "all/done.json")
        and m["paired"] == cfg["paired"] == digest(paired / "paired.json")
        and digest(paired / "geometry.val.jsonl")
        == digest(paired8 / "geometry.val.jsonl")
        and PLANS == digest(src / "all/done.json")
        and len(cases) == len(x) == 500
    ):
        raise ValueError("Incompatible sources")
    net, keys, vocab = load(fit, data, plain, cfg, x)
    dec = Search(keys, vocab)
    z = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy().astype(float)
    draw = [
        tuple(draft(texts[k][i], k) for k in ("geometry", "program"))
        for i in range(500)
    ]
    indices = [index(dec, a) for a in (False, True)]
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "plans": PLANS,
        "development": DEVELOPMENT,
        "paired": cfg["paired"],
        "fit": FIT,
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "plan_conditional_links",
                    "plan_presence_mass",
                    "marginal_draw",
                    "boundary_bundles",
                    "propose_bundle_graphs",
                    "train_pair_readout",
                    "project_stitch_addresses",
                    "score_stitch_program",
                    "decode_boundary_bundles",
                )
            ),
        },
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        base = checked(src, f, i)["plans"]["joint"]
        r = predict(i, z[i - 1], base, dec, indices, draw)
        rows.append(
            {
                "rank": i,
                "input": f[f"case_{i:03d}.json"],
                "design": cases[i - 1]["design_id"],
                "pred": r,
            }
        )
        if i % 50 == 0 or first:
            print("planned", i, flush=True)
    seal(root / "local_draft_guidance", stamp, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "val", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

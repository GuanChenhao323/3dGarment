"""Audit reweighted and unchanged positions after generation, using private training records."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import compile_actions, encode, records, target_of, train_rows
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from seam_fragments import signature
from train_panel_rebalance import ORIGINAL, balance

from sewable.gen.stitch_program import targets

METHODS = ("base_typed", "typed", "placebo")


def rebuild(keys, vocab, y, stats):
    w, p, found = balance(keys, vocab, y)
    if found != stats:
        raise ValueError("Changed training exposure")
    a, b = w.numpy(), p.numpy()
    starts = np.cumsum([0] + list(map(len, vocab)))
    active = y.numpy() != starts[:-1]
    lookup = {}
    for j, h in enumerate(found["chosen"]):
        for label in range(starts[j], starts[j + 1]):
            ix = np.flatnonzero(y.numpy()[:, j] == label)
            if not np.array_equal(np.sort(a[ix, j]), np.sort(b[ix, j])) or abs(
                a[ix, j].astype(float).sum() - len(ix)
            ) > 1.0e-6 * max(1, len(ix)):
                raise ValueError("Changed histogram or total")
            context = active[ix, h] if h >= 0 else np.zeros(len(ix), dtype=bool)
            sizes = np.bincount(context.astype(int), minlength=2)
            for is_present, count in enumerate(sizes):
                value = "unit"
                if min(sizes) >= 8 and count != sizes[1 - is_present]:
                    value = "up" if count < sizes[1 - is_present] else "down"
                subset = a[ix[context == is_present], j]
                if (
                    count
                    and not {
                        "unit": np.all(subset == 1),
                        "up": np.all(subset > 1),
                        "down": np.all(subset < 1),
                    }[value]
                ):
                    raise ValueError("Unexpected weight direction")
                lookup[j, vocab[j][label - starts[j]], bool(is_present)] = value
    return lookup


def tally(keys, vocab, plans, truth, chosen, lookup):
    decoded = {}
    for k in METHODS:
        v = plans[k]
        if "actions" not in v:
            decoded[k] = None
            continue
        pick = {
            key: opts[t] for key, opts, t in zip(keys, vocab, v["picks"], strict=True)
        }
        if compile_actions(pick) != v["actions"]:
            raise ValueError("Decoded sequence mismatch")
        decoded[k] = pick
    cells = {}
    for j, key in enumerate(keys + sorted(set(truth).difference(keys))):
        target = truth.get(key, ())
        group = "outside"
        if j < len(keys):
            h = chosen[j]
            group = lookup.get((j, target, h >= 0 and keys[h] in truth), "unseen")
        name = "_".join(
            [
                "panel" if len(key) == 1 else "seam",
                "present" if target else "absent",
                group,
            ]
        )
        c = cells.setdefault(name, Counter())
        c["n"] += 1
        hit = {
            k: int(s is not None and s.get(key) == target) for k, s in decoded.items()
        }
        c.update(hit)
        for k in METHODS[1:]:
            c[k + "_fixed"] += int(hit[k] > hit["base_typed"])
            c[k + "_lost"] += int(hit[k] < hit["base_typed"])
    return {k: dict(v) for k, v in sorted(cells.items())}


def table(rows):
    out = []
    for tag, n in SUPPORT.items():
        group = [r for r in rows if tag == "all" or r[tag]]
        if len(rows) == 500 and len(group) != n:
            raise ValueError("Bad cohort")
        for k in sorted({k for r in group for k in r["cells"]}):
            counts = [r["cells"][k] for r in group if k in r["cells"]]
            sums = Counter()
            for c in counts:
                sums.update(c)
            out.append(
                {"support": tag, "cell": k, "designs": len(counts), **dict(sums)}
            )
    return {"rebalance_exposure.csv": out}


def run(data, paired, refs, root, first, published):
    private(root)
    torch.set_num_threads(1)
    draw = root / "panel_rebalance_draw"
    grade = root / "panel_rebalance_grade"
    fit = root / "panel_rebalance_fit/all/done.json"
    original = root / "typed_fit/all/done.json"
    dm, df = inputs(draw, "all", "plan_panel_rebalance")
    gm, gf = inputs(grade, "all", "grade_panel_rebalance")
    if not (
        gm["inputs"][draw.name] == digest(draw / "all/done.json")
        and dm["fit"] == digest(fit)
        and dm["paired"] == gm["paired"] == digest(paired / "paired.json")
        and gm["refs"] == digest(refs)
        and digest(original) == ORIGINAL
    ):
        raise ValueError("Drift")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/panel-rebalance-exposure.md")),
        "grade": digest(grade / "all/done.json"),
        "helpers": {
            **gm["helpers"],
            **signature(
                ("boundary_bundles", "grade_panel_rebalance", "train_panel_rebalance")
            ),
        },
    }
    keys, vocab, y, _ = train_rows(data, paired, dm, 10000)
    bank = read(original)
    if json.loads(json.dumps([keys, vocab])) != [bank["keys"], bank["vocab"]]:
        raise ValueError("Different options")
    stats = read(fit)["counts"]
    index = rebuild(keys, vocab, y, stats)
    truth = cohort(paired, refs)
    val = list(records(paired / "geometry.val.jsonl"))
    rows = []
    excluded = Counter()
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        row = checked(grade, gf, i)
        if row["input"][draw.name] != df[name]:
            raise ValueError("Wrong plan")
        pred = checked(draw, df, i)
        obj = json.loads(targets(truth[i - 1], excluded=excluded)["geometry"])
        tgt = encode(obj)
        if val[i - 1]["garment_id"] != truth[i - 1]["garment_id"] or tgt != encode(
            json.loads(target_of(val[i - 1]))
        ):
            raise ValueError("Reference does not encode the validation structure")
        cells = tally(keys, vocab, pred["plans"], tgt, stats["chosen"], index)
        rows.append(
            {
                "rank": i,
                "input": gf[name],
                "cells": cells,
                "unseen": row["unseen"],
                "novel": row["novel"],
            }
        )
    print("Non-stitch constraints outside the address list", dict(excluded))
    out = root / "panel_rebalance_local"
    part = "first" if first else "all"
    t = table(rows)
    if not published:
        seal(out, stamp, rows, first, t)
    old, files = inputs(out, part, Path(__file__).stem)
    if old != stamp or any(
        checked(out, files, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Drift in local decisions")
    for name, summary in t.items():
        path = out / part / name
        if (
            render(summary) != path.read_bytes()
            or published
            and path.read_bytes() != (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Wrong aggregate")
        print(name, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "paired", "refs", "root"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

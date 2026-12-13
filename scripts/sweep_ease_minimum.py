"""Sensitivity to a conservative minimum inferred ease ratio, at fixed Separate geometry."""

import argparse
import json
import math
from collections import defaultdict
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
from action_lookup import addresses, vote
from add_ease_instructions import attach, infer, role
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_port_stream import checked
from grade_added_ease import measure
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import SCRIPT_NAMES, expected, materialize, score
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

GRID = tuple(range(11))
FIELDS = (
    "ease_pred",
    "ease_kind",
    "ease_side",
    "ease_three",
    "amount",
    "full_rule",
    "joint",
    "joint_exact",
)
NAMES = (
    *SCRIPT_NAMES,
    "compare_ease_labels",
    "compare_ease_labels",
    "sweep_ease_minimum",
)


def conservative(items, k):
    if k not in GRID:
        raise ValueError("Invalid minimum")
    bound = math.log1p(k / 100)
    return vote(
        [(0, 0.0) if r and (k == 10 or v < bound) else (r, v) for r, v in items]
    )


def training(data):
    p = read(data / "protocol.json")
    if p["pilot"] or any(
        p["files"][k] != digest(data / k) for k in ("geometry.npy", "shapes.npz")
    ):
        raise ValueError("Changed training cohort")
    y = np.load(data / "geometry.npy", allow_pickle=False)
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        t = z["steps"][:, 0]
        offsets = z["offsets"]
    if (
        len(offsets) != 10001
        or offsets[0] != 0
        or offsets[-1] != len(y)
        or len(t) != len(y)
    ):
        raise ValueError("Incomplete training")
    full = defaultdict(list)
    local = defaultdict(list)
    for i, j in pairwise(offsets):
        key, _, slots = addresses(t[i:j].tolist())
        for pos, side, ctx in slots:
            k, v = y[i + pos]
            if k >= 3:
                continue
            item = (role(k, side), float(v))
            full[key, pos].append(item)
            local[ctx].append(item)

    @lru_cache(None)
    def decisions(store, key):
        values = (full if store == "full" else local).get(key, ())
        return tuple(conservative(values, k) for k in GRID)

    return full, decisions


def classify(tables, t, prior):
    full, choose = tables
    key, _, slots = addresses(t)
    cache = {
        (key, pos): choose("full", (key, pos))
        if (key, pos) in full
        else choose("local", ctx)
        for pos, _, ctx in slots
    }
    return {
        str(k): infer(({x: v[k] for x, v in cache.items()}, {}), t, prior)[1]
        for k in GRID
    }


def prepare(data, pred, lookup, out, first):
    p, ph = inputs(pred, "all", "predict_completed_pairs")
    l, lh = inputs(lookup, "all", "project_action_lookup")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or l["training"] != digest(data / "protocol.json")
        or l["inputs"][0] != digest(pred / "all/done.json")
        or p["paired"] != l["paired"]
    ):
        raise ValueError("Changed archives")
    out.mkdir(exist_ok=True, parents=True)
    tables = training(data)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                ["add_ease_instructions", "action_lookup", "draw_live_address"]
            ),
            "paired": p["paired"],
            "lookup": digest(lookup / "all/done.json"),
            "training": l["training"],
            "grid": list(GRID),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        b = checked(pred, ph, i)
        l = checked(lookup, lh, i)
        if l["input"][0] != ph[f]:
            raise ValueError("Mixed case")
        codes = (
            classify(tables, selected(b["plain"]), l) if l["stream"] is not None else {}
        )
        record_json(
            out / f,
            {"rank": i, "source": stamp, "input": [ph[f], lh[f]], "codes": codes},
        )
        files[f] = digest(out / f)
    finish(out, "first" if first else "all", files)


def assess(ref, records):
    *base, previous, graded, blind = records
    if blind["input"] != previous["input"]:
        raise ValueError("Changed generated path")
    truth = expected(*reference(ref))
    ev = base[4]["scores"]["separate"]
    rows = {}
    if ev["valid"]:
        entries, traces = materialize(*base)
        e = entries["separate"]
        obj = e["drawing"]["geometry"]
        if blind["codes"]["0"] != previous["codes"]["geometry"] or any(
            blind["codes"]["10"]
        ):
            raise ValueError("Sweep endpoints changed")
    prior = graded["scores"]["separate"]
    rows["program"] = {k: prior["program"][k] for k in FIELDS}
    for k in GRID:
        if ev["valid"]:
            codes = attach(e["rules"], blind["codes"][str(k)])
            z = score(
                truth,
                obj["stitches"],
                expand(obj, codes),
                traces["separate"]["correspondence"],
            )
        else:
            z = score(truth, [], [], [])
        stats = measure(ev, z)
        if not k and any(stats[n] != prior["geometry"][n] for n in FIELDS):
            raise ValueError("Original geometric lookup changed")
        rows[str(k)] = {n: stats[n] for n in FIELDS}
    return rows


def report(rows):
    table = []
    pairs = []
    for tag, seq in (("total", rows), ("unseen", [v for v in rows if v["unseen"]])):
        if not seq:
            continue
        for m in ["program", *map(str, GRID)]:
            head = {"support": tag, "n": len(seq), "minimum": m}
            table.append(
                {**head, **{k: sum(x["stats"][m][k] for x in seq) for k in FIELDS}}
            )
            if m == "program":
                continue
            d = np.array(
                [
                    [r["stats"]["program"][k] - r["stats"][m][k] for k in FIELDS]
                    for r in seq
                ]
            )
            for k, v, b in zip(FIELDS, d.T, interval(d), strict=True):
                pairs.append(
                    {
                        **head,
                        "metric": k,
                        "delta": int(v.sum()),
                        "gain": int((v > 0).sum()),
                        "loss": int((v < 0).sum()),
                        "mean_ppm": b[0],
                        "lo_ppm": b[1],
                        "hi_ppm": b[2],
                    }
                )
    return {"thresholds.csv": table, "threshold_pairs.csv": pairs}


def grade(paired, refs, roots, out, first):
    meta, locks = zip(
        *(
            inputs(p, "first" if first and n == NAMES[-1] else "all", n)
            for p, n in zip(roots, NAMES, strict=True)
        ),
        strict=True,
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[-1]["paired"] != digest(paired / "paired.json")
        or meta[-2]["refs"] != digest(refs)
        or meta[-3]["training"] != meta[-1]["training"]
    ):
        raise ValueError("Different sources")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *NAMES,
                    "score_rule_recovery",
                    "grade_added_ease",
                    "summarize_visual_mates",
                )
            ),
            "inputs": [digest(p / "protocol.json") for p in roots],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        records = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if records[-2]["input"][:7] != hh[:7] or records[-2]["input"][-1] != hh[7]:
            raise ValueError("Changed prediction")
        row = {
            "rank": i,
            "source": stamp,
            "input": hh,
            "unseen": records[4]["unseen"],
            "stats": assess(ref, records),
        }
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        rows.append(row)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    b = sub.add_parser("prepare")
    for k in ("data", "pred", "lookup", "out"):
        b.add_argument(k, type=Path)
    b.add_argument("--first", action="store_true")
    b.set_defaults(fn=prepare)
    a = sub.add_parser("grade")
    for k in ("paired", "refs"):
        a.add_argument(k, type=Path)
    a.add_argument("roots", type=Path, nargs=len(NAMES))
    a.add_argument("out", type=Path)
    a.add_argument("--first", action="store_true")
    a.set_defaults(fn=grade)
    args = vars(ap.parse_args())
    args.pop("fn")(**args)

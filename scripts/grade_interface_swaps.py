"""Separate support introduced in training from correct blind selections."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from check_slot_incidence import graph, isomorphic, signature_key, trace
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from decode_interface_swaps import ORIGINAL
from draw_port_stream import checked
from grade_typed_links import METRICS
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval
from train_interface_swaps import ARMS, FIT, PLAN, actions

PRIOR = "5d25df1376d02d8bb8469170c654f0ede2cb394f3dd1f617c4f7c0aea483c61b"
CONTROLS = ("replay", "horizontal", "local", "mixed")
METHODS = ("vertical", *CONTROLS)


class Support:
    def __init__(self):
        self.bank = defaultdict(list)
        self.exact = {}
        self.counts = []

    def match(self, data, source=None):
        h = hashlib.sha256(repr(contour_key(*data)).encode()).hexdigest()
        bucket = self.bank[signature_key(data)]
        g = graph(data)
        old = next((tag for v, tag in bucket if isomorphic(g, v)), None)
        if source:
            if old is None:
                bucket.append((g, source))
                old = source
            self.exact.setdefault(h, source)
        return h, old or "absent", self.exact.get(h, "absent")

    def snapshot(self, k, n):
        self.counts.append(
            {
                "stage": k,
                "named": n,
                "graphs": sum(map(len, self.bank.values())),
                "contours": len(self.exact),
            }
        )


def inventory(root):
    spec = root / "quadrant_fit/all/done.json"
    folder = root / "swap_fit/all"
    m = read(spec)
    info = read(folder / "done.json")["support"]
    if digest(spec) != FIT or digest(folder / "support.npz") != info["archive"]:
        raise ValueError("Changed label set")
    keys = list(map(tuple, m["keys"]))
    vocab = m["vocab"]
    base = np.cumsum([0] + list(map(len, vocab)))[:-1]
    with np.load(folder / "support.npz", allow_pickle=False) as z:
        y = z["labels"]
    if len(y) != info["total"]:
        raise ValueError("Wrong coverage")
    bank = Support()
    for i, row in enumerate(y):
        if i == info["train"]:
            bank.snapshot("train", i)
        bank.match(
            trace(actions(keys, vocab, base, row)),
            "train" if i < info["train"] else "added",
        )
    bank.snapshot("union", len(y))
    return bank


def evaluate(pred, prev, ref, bank, hashes):
    target = structure(json.loads(ref["geometry_text"]))
    group, g, c = bank.match(target)
    if not (
        pred["rank"] == prev["rank"]
        and pred["input"] == prev["input"][0]
        and prev["group"] == group
        and ("unseen" in prev["tags"]) == (c != "train")
        and ("novel" in prev["tags"]) == (g != "train")
    ):
        raise ValueError("Wrong reference or training inventory")
    scores = {k: prev["scores"][k] for k in ("local", "mixed")}
    for k in ARMS:
        p = pred["plans"][k]
        s = compare(shape(p["actions"]) if "actions" in p else None, target)
        scores[k] = {m: s[m] for m in METRICS}
    tags = ["all"]
    for status, tag in [(g, "novel"), (c, "unseen")]:
        if status != "train":
            tags.extend([tag, tag + "_" + status])
    return {
        "rank": pred["rank"],
        "input": hashes,
        "group": group,
        "tags": tags,
        "scores": scores,
    }


def gate(scores, pairs):
    def v(k, t="all", metric="incidence"):
        (row,) = [r for r in scores if r["support"] == t and r["method"] == k]
        return row[metric]

    (b,) = [r for r in pairs if r["control"] == "replay" and r["metric"] == "incidence"]
    lead = v("vertical") - max(v(k) for k in CONTROLS)
    novel = v("vertical", "novel") - max(v(k, "novel") for k in ("local", "replay"))
    exact = v("vertical", metric="exact") - max(
        v(k, metric="exact") for k in ("local", "replay")
    )
    lower = min(b["lo_ppm"], b["graph_lo"])
    return {
        "lead": lead,
        "novel": novel,
        "exact": exact,
        "lower_ppm": lower,
        "draw": int(min(lead, novel, lower) > 0 and exact >= 0),
    }


def tables(rows, counts):
    scores = []
    pairs = []
    for tag, n in [
        ("all", 500),
        ("unseen", 111),
        ("novel", 42),
        *(
            (k + "_" + s, None)
            for k in ("novel", "unseen")
            for s in ("added", "absent")
        ),
    ]:
        g = [r for r in rows if tag in r["tags"]]
        if n is not None and len(g) != n:
            raise ValueError("Wrong denominator")
        for k in METHODS:
            scores.append(
                {
                    "support": tag,
                    "method": k,
                    "n": len(g),
                    **{m: sum(r["scores"][k][m] for r in g) for m in METRICS},
                }
            )
    for k in CONTROLS:
        x = np.array(
            [
                [r["scores"]["vertical"][m] - r["scores"][k][m] for m in METRICS]
                for r in rows
            ]
        )
        groups = cluster([r["group"] for r in rows], x)
        for m, t, (avg, lo, hi), a in zip(
            METRICS, x.T, interval(x), groups, strict=True
        ):
            if avg != a["delta_ppm"] or a["groups"] != 325:
                raise ValueError("Changed bootstrap groups")
            pairs.append(
                {
                    "method": "vertical",
                    "control": k,
                    "metric": m,
                    "gain": int(sum(t > 0)),
                    "loss": int(sum(t < 0)),
                    "delta_ppm": avg,
                    "lo_ppm": lo,
                    "hi_ppm": hi,
                    "graph_lo": a["lo_ppm"],
                    "graph_hi": a["hi_ppm"],
                }
            )
    return {
        "swap_inventory.csv": counts,
        "swap_scores.csv": scores,
        "swap_pairs.csv": pairs,
        "swap_gate.csv": [gate(scores, pairs)],
    }


def run(root, paired, refs, first, published):
    private(root)
    pred = root / "swap_plans"
    orig = root / "quadrant_grade"
    out = root / "swap_checked"
    p, idx = inputs(pred, "all", "decode_interface_swaps")
    a, oid = inputs(orig, "all", "grade_quadrant_plans")
    if not (
        digest(orig / "all/done.json") == PRIOR
        and a["sources"][0] == p["original"] == ORIGINAL
        and p["plan"] == digest(PLAN)
        and digest(root / "swap_fit/all/done.json") == p["fit"]
        and digest(paired / "paired.json") == p["paired"]
    ):
        raise ValueError("Stale inputs")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **p["helpers"],
            **signature(
                (
                    "decode_interface_swaps",
                    "grade_quadrant_plans",
                    "score_prefix_beam",
                    "check_slot_incidence",
                    "stitch_topology",
                )
            ),
        },
        "plan": p["plan"],
        "pred": digest(pred / "all/done.json"),
        "prior": PRIOR,
        "refs": digest(refs),
    }
    if published:
        old, files = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Changed sources")
    bank = inventory(root)
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        row = evaluate(
            checked(pred, idx, i),
            checked(orig, oid, i),
            truth[i - 1],
            bank,
            [idx[name], oid[name]],
        )
        if published and {**row, "source": digest(out / "protocol.json")} != checked(
            out, files, i
        ):
            raise ValueError("Changed score")
        rows.append(row)
    t = {} if first else tables(rows, bank.counts)
    if published:
        if any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed aggregate")
        print("Verified label inventory, all predictions and scores")
        return
    seal(out, meta, rows, first, t)
    for v in t.values():
        print(render(v[:15]).decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))

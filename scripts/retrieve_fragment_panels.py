"""Choose complementary training designs using only image similarity and training records."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from find_minimum_panel_ports import OLD
from fit_stitch_address_table import config
from fragment_cover import Layout, graph
from generate_connected_donors import library
from grade_typed_links import SUPPORT
from marginal_draw import seal
from measure_fragment_cover import SEALED
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from visual_gather_votes import FEATURES, features

METHODS = ("near", "stride", "boundary", "roles", "shift", "pool")
METRICS = (
    "boundary",
    "roles",
    "intact_boundary",
    "intact_roles",
    "missing_boundary",
    "missing_roles",
)


def greedy(order, bank):
    sets = [bank[i] for i in order]
    weight = Counter()
    postings = {}
    for i, items in enumerate(sets):
        for x in items:
            weight[x] += 65536 // (i + 1)
            postings.setdefault(x, []).append(i)
    available = set(weight)
    scores = [sum(weight[x] for x in items) for items in sets]
    output = []
    for i in range(64):
        j = i if i < 32 else scores.index(max(scores))
        scores[j] = -1
        output.append(order[j])
        for x in sets[j] & available:
            for v in postings[x]:
                if scores[v] >= 0:
                    scores[v] -= weight[x]
        available.difference_update(sets[j])
    return output


def records(row):
    t = Layout(row)

    def read(typed):
        return [t.code(1 << i, typed)[0] for i in range(len(t.panels))], tuple(
            sorted(t.code(m, typed)[0] for m in t.components)
        )

    return read(False), read(True)


def train(paired):
    return [records(graph((s, t), ops=ops)) for s, t, ops in library(paired)]


def select(feat, root, ranks, bank):
    src = root / "connected_donors"
    meta, files = inputs(src, "all", "generate_connected_donors")
    if digest(src / "all/done.json") != SEALED or meta["features"] != FEATURES:
        raise ValueError("Feature archive")
    x, q = features(feat)
    ids = np.argsort(-(q @ x.T), kind="stable")[:, :512].tolist()
    labels = [[frozenset(row[j][0]) for row in bank] for j in range(2)]
    saved = {}

    def role(i):
        if i not in saved:
            saved[i] = greedy(ids[i], labels[1])
        return saved[i]

    rows = []
    for i in ranks:
        order = ids[i - 1]
        if checked(src, files, i)["neighbors"] != order[:64]:
            raise ValueError("Changed retrieval")
        options = [
            order[:64],
            order[:32] + order[32::15],
            greedy(order, labels[0]),
            role(i - 1),
            role((i - 1 + 250) % 500),
            order,
        ]
        if any(len(o) != len(set(o)) or len(o) != 64 for o in options[:-1]):
            raise ValueError("Bad list")
        rows.append({"rank": i, "lists": dict(zip(METHODS, options, strict=True))})
    return rows


def score(target, bank, ids):
    v = {}
    for j, k in enumerate(("boundary", "roles")):
        single, whole = target[j]
        available = set()
        intact = False
        for i in ids:
            panels, design = bank[i][j]
            available.update(panels)
            intact |= whole == design
        count = sum(x not in available for x in single)
        v[k] = int(count == 0)
        v["missing_" + k] = count
        v["intact_" + k] = int(intact)
        if intact and count:
            raise ValueError("Lost intact panel")
    return v


def tables(rows, first):
    if first:
        return {}
    counts = []
    pairs = []
    for sub, n in SUPPORT.items():
        group = [r["scores"] for r in rows if sub == "all" or r[sub]]
        if len(group) != n:
            raise ValueError("Population changed")
        for m in METHODS:
            counts.append(
                {
                    "subset": sub,
                    "n": n,
                    "arm": m,
                    **{k: sum(v[m][k] for v in group) for k in METRICS},
                }
            )
            if m in ("pool", "roles"):
                continue
            for k in METRICS[:4]:
                d = [v["roles"][k] - v[m][k] for v in group]
                pairs.append(
                    {
                        "subset": sub,
                        "n": n,
                        "baseline": m,
                        "metric": k,
                        "gain": d.count(1),
                        "loss": d.count(-1),
                        "delta": sum(d),
                    }
                )
    return {"piecechoice_counts.csv": counts, "piecechoice_paired.csv": pairs}


def grade(root, paired, refs, ranks, bank):
    out = root / "fragment_lists"
    _, files = inputs(out, "all", Path(__file__).stem)
    src = root / "panel_port_limit"
    _, idx = inputs(src, "all", "check_panel_port_limit")
    if digest(src / "all/done.json") != OLD:
        raise ValueError("Changed ceiling")
    truth = cohort(paired, refs)
    rows = []
    for i in ranks:
        r = truth[i - 1]
        target = records(
            graph(
                structure(json.loads(r["geometry_text"])), truth=expected(*reference(r))
            )
        )
        options = checked(out, files, i)["lists"]
        v = {k: score(target, bank, options[k]) for k in METHODS}
        old = checked(src, idx, i)
        for k in ("boundary", "roles"):
            if len(old["scores"]["nearest64"][k]["miss"]) != v["near"]["missing_" + k]:
                raise ValueError("Coverage changed")
            if any(v[m][k] > v["pool"][k] for m in METHODS if m != "shift"):
                raise ValueError("Pool containment")
        name = f"case_{i:03d}.json"
        rows.append(
            {
                "rank": i,
                "input": [files[name], idx[name]],
                "unseen": old["unseen"],
                "novel": old["novel"],
                "scores": v,
            }
        )
    return rows


def run(root, paired, feat, refs, first, published, evaluate):
    private(root)
    out = root / ("fragment_list_scores" if evaluate else "fragment_lists")
    cfg = config(paired)
    if (
        cfg
        != inputs(root / "connected_donors", "all", "generate_connected_donors")[0][
            "training"
        ]
    ):
        raise ValueError("Training drift")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "fragment_cover",
                "connected_seam_cuts",
                "audit_ordered_instructions",
                "generate_connected_donors",
                "fit_stitch_address_table",
                "visual_gather_votes",
                "find_minimum_panel_ports",
                "marginal_draw",
                "score_stitch_program",
                "score_rule_recovery",
                "score_coupled_images",
                "stitch_topology",
                "compare_vertex_transfer",
                "draw_port_stream",
            )
        ),
        "train": cfg,
        "source": SEALED,
        "features": FEATURES,
        "plan": digest(Path("docs/fragment-retrieval.md")),
    }
    ranks = list(PILOT if first else range(1, 501))
    bank = train(paired)
    if evaluate:
        stamp.update(
            lists=digest(root / "fragment_lists/all/done.json"),
            refs=digest(refs),
            ceiling=OLD,
        )
        rows = grade(root, paired, refs, ranks, bank)
    else:
        rows = select(feat, root, ranks, bank)
    part = "first" if first else "all"
    t = tables(rows, first) if evaluate else {}
    if not published:
        seal(out, stamp, rows, first, t)
    info, files = inputs(out, part, Path(__file__).stem)
    if info != stamp:
        raise ValueError("Changed protocol")
    for r in rows:
        if checked(out, files, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed case")
    for name, data in t.items():
        f = out / part / name
        if (
            render(data) != f.read_bytes()
            or published
            and render(data) != (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Table drift")
        print(name, digest(f))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("paired", type=Path)
    p.add_argument("refs", type=Path)
    p.add_argument("feat", type=Path)
    p.add_argument("--evaluate", action="store_true")
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

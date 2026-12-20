"""Check price training against original, batch and operation controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_anchored_links import diagnose, roster_table
from grade_switch_margin import evaluate
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from seam_fragments import signature
from summarize_visual_mates import interval
from train_port_prices import ARMS_PLUS
from train_typed_links import ARMS


def tables(rows):
    scores = []
    pairs = []
    methods = (*ARMS_PLUS, *("base_" + a for a in ARMS))
    for label, n in SUPPORT.items():
        g = [r for r in rows if label == "all" or r[label]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Changed denominator")
        if not g:
            continue
        for m in methods:
            scores.append(
                dict(
                    support=label,
                    method=m,
                    n=len(g),
                    **{k: sum(r["scores"][m][k] for r in g) for k in g[0]["scores"][m]},
                )
            )
        if len(rows) != 500:
            continue
        for a, b in [
            *((m, "base_" + m) for m in ARMS),
            ("typed", "batch"),
            ("typed", "shuffled"),
            ("typed", "marginal"),
        ]:
            metrics = (
                "both",
                "incidence",
                "oriented",
                "exact",
                "kind",
                "donor",
                "full",
                "named",
            )
            delta = np.array(
                [[r["scores"][a][k] - r["scores"][b][k] for k in metrics] for r in g]
            )
            pooled = cluster([r["group"] for r in g], delta)
            for k, col, (avg, lo, hi), t in zip(
                metrics, delta.T, interval(delta), pooled, strict=True
            ):
                pairs.append(
                    {
                        "support": label,
                        "method": a,
                        "control": b,
                        "metric": k,
                        "n": len(g),
                        "gain": int(sum(col > 0)),
                        "loss": int(sum(col < 0)),
                        "delta_ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                        "groups": t["groups"],
                        "graph_lo": t["lo_ppm"],
                        "graph_hi": t["hi_ppm"],
                    }
                )
    out = {"price_scores.csv": scores}
    if pairs:
        out["price_effects.csv"] = pairs
    return out


def passes(records):
    index = {(x["support"], x["method"]): x for x in records}
    score = index["novel", "typed"]["incidence"]
    return (
        index["all", "typed"]["full"] > index["all", "marginal"]["full"]
        and all(
            score >= index["novel", c]["incidence"] + 2 for c in ("base_typed", "batch")
        )
        and all(
            index["all", "typed"][k] >= index["all", "base_typed"][k]
            for k in ("incidence", "full")
        )
    )


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        "port_price_draw": "plan_port_prices",
        "typed_grade": "grade_typed_links",
        "interval_grade": "grade_interval_neighbors",
        "typed_draw": "plan_typed_links",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in sources}
    a, b, c, _ = [z[0] for z in src.values()]
    if not (
        a["original"] == b["draw"] == hashes["typed_draw"]
        and a["fit"] == digest(root / "port_price_fit/all/done.json")
        and a["plan"] == digest(Path("docs/port-prices.md"))
        and a["paired"] == c["paired"] == digest(paired / "paired.json")
        and b["refs"] == c["refs"] == digest(refs)
    ):
        raise ValueError("Unpaired data")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": a["plan"],
        "inputs": hashes,
        "refs": c["refs"],
        "paired": c["paired"],
        "helpers": signature(
            (
                *sources.values(),
                "grade_anchored_links",
                "train_port_prices",
                "grade_switch_margin",
                "grade_conditional_links",
                "score_prefix_beam",
                "stitch_topology",
                "audit_ordered_instructions",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "audit_realized_graphs",
                "cluster_plan_rules",
                "summarize_visual_mates",
                "marginal_draw",
            )
        ),
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        ids = {k: f[name] for k, (_, f) in src.items()}
        row, old, prev, original = [
            checked(root / k, f, i) for k, (_, f) in src.items()
        ]
        if not (
            row["input"] == ids["typed_draw"] == old["input"][0]
            and all(row["plans"]["base_" + k] == original["plans"][k] for k in ARMS)
        ):
            raise ValueError("Different plans")
        ref = truth[i - 1]
        v = evaluate(row, old, prev, ref)
        names = [p["name"] for p in json.loads(ref["geometry_text"])["panels"]]
        roster = {
            k: diagnose(
                names, row["local"][k], row["plans"][k].get("slots"), s["incidence"]
            )
            for k, s in v["scores"].items()
        }
        rows.append(dict(rank=i, input=ids, **v, roster=roster))
    out = root / "port_price_grade"
    data = tables(rows)
    data["price_rosters.csv"] = roster_table(rows)
    if not first:
        print("Development screen", passes(data["price_scores.csv"]))
    if not published:
        seal(out, stamp, rows, first, data)
    part = "first" if first else "all"
    m, files = inputs(out, part, Path(__file__).stem)
    if stamp != m or any(
        checked(out, files, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different evaluation")
    for k, t in data.items():
        path = out / part / k
        if (
            path.read_bytes() != render(t)
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

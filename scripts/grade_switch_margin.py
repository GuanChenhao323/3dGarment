"""Grade original and margin-trained plans using a common reference and archived controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_interval_neighbors import grade
from grade_typed_links import METRICS, SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval
from train_typed_links import ARMS


def evaluate(row, old, prev, ref):
    tgt = structure(json.loads(ref["geometry_text"]))
    truth = expected(*reference(ref))
    target = rings(annotated(tgt, truth=truth), True)
    result = {}
    for arm, v in row["plans"].items():
        raw = tally(v, tgt, None)
        x = {k: raw[k] for k in METRICS}
        z = {"level": 0, "three": 0, "match": 0, "full_rule": 0}
        if x["valid"]:
            ops = v["mode" if arm.endswith("marginal") else "operations"]
            z = grade(named(v), ops, truth, target, x["oriented"])
        if int(z["level"] > 0) != x["oriented"]:
            raise ValueError("Oriented order check differs")
        if arm.startswith("base_"):
            k = arm[5:]
            if old["scores"][k] != x or prev["results"][k + "_1212"]["original"] != z:
                raise ValueError("Baseline disagrees")
        result[arm] = dict(
            **x,
            kind=int(z["level"] >= 2),
            donor=int(z["level"] >= 3),
            full=int(z["level"] == 4),
            three=z["three"],
            match=z["match"],
            named=z["full_rule"],
        )
    return dict(scores=result, **{k: old[k] for k in ("group", "novel", "unseen")})


def tables(rows):
    scores = []
    pairs = []
    methods = (*ARMS, *("base_" + a for a in ARMS))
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
    out = {"switchmargin_scores.csv": scores}
    if pairs:
        out["switchmargin_effects.csv"] = pairs
    return out


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        "switch_margin_draw": "plan_switch_margin",
        "typed_grade": "grade_typed_links",
        "interval_grade": "grade_interval_neighbors",
        "typed_draw": "plan_typed_links",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in sources}
    a, b, c, _ = [z[0] for z in src.values()]
    if not (
        a["original"] == b["draw"] == hashes["typed_draw"]
        and a["fit"] == digest(root / "switch_margin_fit/all/done.json")
        and a["plan"] == digest(Path("docs/switch-margin.md"))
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
        rows.append(dict(rank=i, input=ids, **evaluate(row, old, prev, truth[i - 1])))
    out = root / "switch_margin_grade"
    data = tables(rows)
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

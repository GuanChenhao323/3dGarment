"""Score all image ablations on the same designs and audit roster changes."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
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

METHODS = ("base_typed", "coarse", "fine", "rotate")
PAIRS = (
    ("fine", "coarse"),
    ("fine", "rotate"),
    ("fine", "base_typed"),
    ("coarse", "base_typed"),
)
METRICS = {
    "scores": ("both", "incidence", "oriented", "exact", "kind", "donor", "full"),
    "roster": ("local", "final", "missing", "extra", "after_missing", "after_extra"),
}
COUNTS = ("missing", "extra", "after_missing", "after_extra")


def change(values):
    return {
        "gain": sum(max(v, 0) for v in values),
        "loss": sum(max(-v, 0) for v in values),
        "better": sum(v > 0 for v in values),
        "worse": sum(v < 0 for v in values),
    }


def tables(rows):
    scores = []
    pairs = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Missing designs")
        if not g:
            continue
        for method in METHODS:
            v = [r["scores"][method] for r in g]
            scores.append(
                dict(
                    support=tag,
                    n=len(g),
                    method=method,
                    **{k: sum(z[k] for z in v) for k in v[0]},
                )
            )
        for a, b in PAIRS:
            for group, keys in METRICS.items():
                for k in keys:
                    sign = -1 if k in COUNTS else 1
                    ds = [sign * (r[group][a][k] - r[group][b][k]) for r in g]
                    pairs.append(
                        dict(
                            support=tag,
                            n=len(g),
                            method=a,
                            control=b,
                            metric=k,
                            **change(ds),
                        )
                    )
    return {
        "spatial_scores.csv": scores,
        "spatial_effects.csv": pairs,
        "spatial_rosters.csv": roster_table(rows),
    }


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        "spatial_draw": "plan_spatial_panels",
        "typed_grade": "grade_typed_links",
        "interval_grade": "grade_interval_neighbors",
        "typed_draw": "plan_typed_links",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in sources}
    a, b, c, _ = [z[0] for z in src.values()]
    if not (
        a["original"] == b["draw"] == hashes["typed_draw"]
        and a["fit"] == digest(root / "spatial_fit/all/done.json")
        and a["plan"] == digest(Path("docs/spatial-panels.md"))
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
                "grade_switch_margin",
                "grade_anchored_links",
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
            and row["plans"]["base_typed"] == original["plans"]["typed"]
            and set(row["plans"]) == set(row["local"]) == set(METHODS)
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
    out = root / "spatial_grade"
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

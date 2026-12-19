"""Locate paired changes relative to warnings in the reference construction."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from harvest_roundtrip import LOCK
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from summarize_visual_mates import interval

SPEC = Path("docs/reference-sensitivity.md")
SOURCES = {
    "reference_roundtrip": (
        "harvest_roundtrip",
        "24c80dd8ef7cded6b34f5fb21f71da0a6940d82f7d770cd6a808668741384ced",
    ),
    "cumulative_grade": (
        "grade_motion_limits",
        "040e83923a33d6f95070079d3f0d9d40ae1250c7748f8ded9438729ce0ac283a",
    ),
}
BASE = Path("reports/cumulative_scores.csv")
LABELS = (
    "intent_uncertain",
    "program_mismatch_unexplained",
    "program_warning",
    "other",
)
CONTROL = (
    ("mode", "scaled"),
    ("measured", "scaled"),
    ("equal", "scaled"),
    ("program", "direct"),
)
FIELDS = ("retained", "retained_joint")


def tags(a):
    flag = {x for s in a["seams"] for x in s["flags"]}
    fail = any(s["errors"]["decoded"] > 3 for s in a["seams"])
    return (
        "flagged" if flag.intersection(LABELS[:2]) else "unflagged",
        "warning" if LABELS[2] in flag else "silent",
        "over" if fail else "within",
        "clean" if not fail and not a["stored"] else "other",
    )


def provenance(refs):
    rows = []
    for tag in LABELS:
        seams = [
            s
            for r in refs
            for s in r["seams"]
            if next((k for k in LABELS if k in s["flags"]), "other") == tag
        ]
        e = [s["errors"] for s in seams]
        bad = [v for v in e if v["harvest"] > 3.0]
        rows.append(
            {
                "label": tag,
                "n": len(e),
                "harvest": len(bad),
                "above10": sum(v["harvest"] > 10 for v in bad),
                "above30": sum(v["harvest"] > 30 for v in bad),
                "decoded": sum(v["decoded"] > 3 for v in e),
                "ratio_changes_raw": sum(
                    (v["harvest"] > 3) != (v["ratio"] > 3) for v in e
                ),
                "ratio_changes_decoded": sum(
                    (v["geometry"] > 3) != (v["decoded"] > 3) for v in e
                ),
            }
        )
    return rows


def group_rows(g, tag, support):
    keys = [(m, k, f) for m, k in CONTROL for f in FIELDS]

    def score(r, m, k, f):
        return r["scores"][m][k][f]

    z = [("program", "scaled", f) for _, _, f in keys]
    delta = np.array(
        [
            [score(r, *a) - score(r, *b) for a, b in zip(z, keys, strict=True)]
            for r in g
        ],
        float,
    )
    spans = interval(delta)
    stats = cluster([r["group"] for r in g], delta)
    output = []
    for key, x, span, stat in zip(keys, delta.T, spans, stats, strict=True):
        m, k, f = key
        a = sum(score(r, "program", "scaled", f) for r in g)
        b = sum(score(r, m, k, f) for r in g)
        if a - b != sum(x) or abs(stat["delta_ppm"] - span[0]) > 1:
            raise ValueError("Mismatched contrast")
        output.append(
            {
                "support": support,
                "stratum": tag,
                "n": len(g),
                "novel": sum(r["novel"] for r in g),
                "complete": sum(score(r, "program", "scaled", "complete") for r in g),
                "arm": m,
                "schedule": k,
                "metric": f,
                "program": a,
                "control": b,
                "higher": int(sum(x > 0)),
                "lower": int(sum(x < 0)),
                "delta_ppm": int(span[0]),
                "lo_ppm": int(span[1]),
                "hi_ppm": int(span[2]),
                "groups": stat["groups"],
                "group_lo": stat["lo_ppm"],
                "group_hi": stat["hi_ppm"],
            }
        )
    return output


def interaction(data):
    result = []
    for tag in ("novel", "familiar"):
        rows = [r["scores"] for r in data if r["novel"] == (tag == "novel")]
        if len(rows) != 42 or any(r["both"]["complete"] != 1 for r in rows):
            raise ValueError("Missing positive control")
        pattern = Counter(
            tuple(r[k]["complete"] for k in ("predicted", "size", "shape"))
            for r in rows
        )
        for key, n in sorted(pattern.items()):
            result.append(
                {
                    "support": tag,
                    "predicted": key[0],
                    "size": key[1],
                    "shape": key[2],
                    "both": 1,
                    "n": n,
                }
            )
    return result


def tables(items, dim):
    output = {}
    with BASE.open() as f:
        base = {
            (r["support"], r["method"], r["schedule"]): r for r in csv.DictReader(f)
        }
    for support in ("outside", "all"):
        rows = [(tags(a), h) for a, h in items if support == "all" or not h["prior"]]
        g = [h for _, h in rows]
        for m, k in (*CONTROL, ("program", "scaled")):
            old = base[support, m, k]
            if len(g) != int(old["n"]) or any(
                sum(r["scores"][m][k][f] for r in g) != int(old[f]) for f in FIELDS
            ):
                raise ValueError("Original score mismatch")
        scores = group_rows(g, "total", support)
        for j in range(4):
            strata = sorted({v[j] for v, _ in rows})
            if len(strata) != 2:
                raise ValueError("Missing partition")
            for name in strata:
                scores.extend(
                    group_rows([r for v, r in rows if v[j] == name], name, support)
                )
        output["refsplit_" + support + ".csv"] = scores
    output["refsplit_flags.csv"] = provenance([a for a, h in items])
    output["refsplit_interaction.csv"] = interaction(dim)
    return output


def run(root, published):
    private(root)
    src = {k: inputs(root / k, "all", v[0]) for k, v in SOURCES.items()}
    path = root / "witness_dimensions"
    _, idx = inputs(path, "all", "witness_dimensions")
    if digest(path / "all/done.json") != LOCK or any(
        digest(root / k / "all/done.json") != v for k, (_, v) in SOURCES.items()
    ):
        raise ValueError("Changed parents")
    items = []
    dim = []
    for i in range(1, 501):
        a, h = [checked(root / k, v[1], i) for k, v in src.items()]
        if h["novel"] != (a["stratum"] == "novel"):
            raise ValueError("Different cohort")
        items.append((a, h))
        if a["stratum"] != "other":
            dim.append(checked(path, idx, i))
    out = root / "reference_sensitivity"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "base": digest(BASE),
        "plan": digest(SPEC),
        "sources": {k: v[1] for k, v in SOURCES.items()},
        "dim": LOCK,
        "helpers": signature(
            (
                *[v[0] for v in SOURCES.values()],
                "cluster_plan_rules",
                "summarize_visual_mates",
                "check_plan_evidence",
                "direct_gather_mode",
                "witness_dimensions",
            )
        ),
    }
    if published:
        old, _ = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Changed protocol")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
    result = tables(items, dim)
    if not published:
        finish(out, "all", {}, result)
    for k, v in result.items():
        if (
            published
            and not render(v)
            == (out / "all" / k).read_bytes()
            == (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Report mismatch")
        print(k, digest(out / "all" / k))
    print(digest(out / "all/done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

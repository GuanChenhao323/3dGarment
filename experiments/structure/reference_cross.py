"""Check cut geometry and directed seam residuals on both sides of reference encoding."""

import argparse
from collections import Counter
from pathlib import Path

from guard_cut_geometry import failures
from trace_ease_sources import (
    VAL,
    ConstraintGraph,
    Pattern,
    _safe_name,
    ratio,
    read_shards,
    reference,
    seam_line_residual,
    trace,
)

from experiments.structure import audit_novel_counts as old
from experiments.structure import boundary_swaps as swaps
from experiments.structure import draw_novel_counts as model

STUDY = "reference_cross"
SPEC = Path("docs/reference-cross.md")
ARCHIVES = {
    swaps.STUDY: "616dcc81b9514f36f3e7eb7eb27a63ca6f9406c33a4f64ca41b237b4fdea3c5f"
}
MODES = ("native", "amount", "geometry", "encoded")
KINDS = ("seam_equal", "ease", "gather")


def crossed(kind, raw, encoded, amount, rounded):
    return {
        k: int(seam_line_residual(kind, *s, r) > 3)
        for k, (s, r) in zip(
            MODES,
            ((raw, amount), (raw, rounded), (encoded, amount), (encoded, rounded)),
            strict=True,
        )
    }


def summarize(items, cuts):
    z = {}
    for k in MODES:
        c = Counter(t["kind"] for t in items if t[k])
        cut = int(bool(cuts[k in ("encoded", "geometry")]))
        z[k] = {
            "cut": cut,
            "over": int(bool(c)),
            "pass": int(not cut and not c),
            "broken": sum(c.values()),
            **{m: c[m] for m in KINDS},
            "lost_seams": sum(t[k] > t["native"] for t in items),
            "gained_seams": sum(t[k] < t["native"] for t in items),
        }
    return z


def evaluate(x, ref, swap):
    # Also authenticates each signed amount, including the rounded values.
    n = trace(x, ref)["n"]
    p = Pattern.from_json(x["pattern"])
    g = ConstraintGraph.from_json(x["constraints"])
    q, h = reference(ref)
    seen = set()
    names = {k: _safe_name(k, seen) for k in p.panels}
    rows = []
    for s in p.stitches:
        c = g.seam_relation_for_stitch(s.a, s.b)
        a, b = [tuple(c.args[k]) for k in ("a", "b")]
        u, v = [(names[k], i) for k, i in (a, b)]
        d = h.seam_relation_for_stitch(u, v)
        first = [p.edge(z).length() for z in (a, b)]
        last = [q.edge(z).length() for z in (u, v)]
        flags = crossed(c.type, first, last, ratio(c), ratio(d))
        rows.append({"kind": c.type, "source": [a, b], "encoded_pair": [u, v], **flags})
    if len(rows) != n:
        raise ValueError("Wrong stitch total")
    cuts = [dict(Counter(k[1] for k in failures(item).elements())) for item in (p, q)]
    scores = summarize(rows, cuts)
    groups = ["all"]
    if swap["novel"]:
        groups.append("novel")
    mismatches = {}
    for k, item in swap["results"].items():
        a = item["scores"]["copy"]
        if k == "image":
            groups.append("exact")
            if not item["scores"]["raw"]["complete"]:
                groups.append("miss")
            if swap["novel"]:
                groups.append("image")
        else:
            groups.append(k)
        mismatches[k] = int(
            not a["signed"]
            or a["ready"] != scores["encoded"]["pass"]
            or a["cut_fail"] != scores["encoded"]["cut"]
        )
    return {
        "groups": groups,
        "cuts": cuts,
        "scores": scores,
        "mismatch": mismatches,
        "stitches": rows,
    }


def tables(rows):
    summary = []
    reasons = []
    if sum(len(r["stitches"]) for r in rows) != 14266:
        raise ValueError("Expected all seams")
    for group, n in (
        ("all", 500),
        ("novel", 42),
        ("exact", 177),
        ("miss", 59),
        ("image", 4),
        ("totals", 6),
        ("profile", 9),
    ):
        sub = [r for r in rows if group in r["groups"]]
        if len(sub) != n:
            raise ValueError("Changed denominator")
        header = {"group": group, "n": n}
        for k in MODES:
            scores = [r["scores"][k] for r in sub]
            diff = [
                s["pass"] - r["scores"]["native"]["pass"]
                for s, r in zip(scores, sub, strict=True)
            ]
            row = {f: sum(s[f] for s in scores) for f in scores[0]}
            both = sum(s["cut"] * s["over"] for s in scores)
            summary.append(
                {
                    **header,
                    "mode": k,
                    "seams": sum(len(r["stitches"]) for r in sub),
                    **row,
                    "only_cut": row["cut"] - both,
                    "only_length": row["over"] - both,
                    "both": both,
                    "gained": diff.count(1),
                    "lost": diff.count(-1),
                    "copy_checks": sum(len(r["mismatch"]) for r in sub),
                    "copy_disagree": sum(sum(r["mismatch"].values()) for r in sub),
                }
            )
        for i, k in enumerate(("native", "encoded")):
            for f in sorted({f for r in sub for f in r["cuts"][i]}):
                reasons.append(
                    {
                        **header,
                        "mode": k,
                        "check": f,
                        "designs": sum(f in r["cuts"][i] for r in sub),
                    }
                )
    return {"reference_cross.csv": summary, "reference_cut_reasons.csv": reasons}


def run(root, paired, refs, shards, published):
    old.private(root)
    old.private(shards)
    cohort = old.cohort(paired, refs)
    parent = root / swaps.STUDY
    idx = old.bind(parent, ARCHIVES[swaps.STUDY])
    data, hs = read_shards(shards, {r["garment_id"] for r in cohort})
    if hs != {f"val-{i:05d}.jsonl": v for i, v in enumerate(VAL)}:
        raise ValueError("Wrong shards")
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "shards": hs,
        "paired": old.digest(paired / "paired.json"),
        "refs": old.digest(refs),
        "helpers": model.signature(
            ("trace_ease_sources", "trace_native_declarations", "guard_cut_geometry")
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale inputs")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            ref = cohort[i - 1]
            z = evaluate(data[ref["garment_id"]], ref, old.checked(parent, idx, i))
            rows.append({"rank": i, "input": [idx[f"case_{i:03d}.json"]], **z})
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs", "shards"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

"""Join sealed image choices to two independently archived grade sets."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import grade_degree_counts as grade
from experiments.structure import select_degree_plans as sel

STUDY = "degree_selection_grade"
HISTORY = {
    grade.original.STUDY: grade.CONTROL,
    grade.STUDY: "3b65dbdd7c2dd5910ae214429e61ee2d6285bba98133c3be968e65e3d0dfa8d4",
}
METRICS = grade.METRICS
PAIRS = (
    ("joint", "structure"),
    ("profile", "structure"),
    *((k, b) for k in ("structure", "joint") for b in ("height", "slot")),
)


def join(items, sig):
    pick, a, b = items
    for k in (sel.prev.STUDY, sel.pred.prior.STUDY):
        if a["input"][k] != pick["input"][k]:
            raise ValueError("Tuple grade mismatch")
    for k in (sel.pred.STUDY, sel.pred.prior.STUDY):
        if b["input"][k] != pick["input"][k]:
            raise ValueError("Count grade mismatch")
    if b["input"][grade.original.STUDY] != sig[grade.original.STUDY] or any(
        a[k] != b[k] for k in ("group", "unseen", "novel")
    ):
        raise ValueError("Cohort drift")
    for k in ("height", "incident"):
        if a["outputs"][k] != b["outputs"][k]:
            raise ValueError("Anchor drift")
    o = {**a["outputs"], **b["outputs"]}
    if set(o) != set(sel.ARMS) or b["missing_count"] != int(
        not any(v["stitches"] for v in a["outputs"].values())
    ):
        raise ValueError("Incomplete plan grades")
    oracle = {
        m: (min if m == "failed" else max)(v[m] for v in o.values()) for m in METRICS
    }
    selected = {k: o[pick["select"][k]] for k in sel.MODES}
    return {
        **{k: b[k] for k in ("group", "unseen", "novel", "missing_count")},
        "select": pick["select"],
        "distinct": pick["distinct"],
        "outputs": {**o, **selected, "union": oracle},
    }


def partition(seq, mode):
    counts = sum(r["outputs"]["union"]["stitches"] for r in seq)
    graph = sum(r["outputs"]["union"]["incidence"] for r in seq)
    hit = sum(r["outputs"][mode]["incidence"] for r in seq)
    if not 0 <= hit <= graph <= counts <= len(seq):
        raise ValueError("Invalid ceiling")
    return {
        "no_count": len(seq) - counts,
        "no_graph": counts - graph,
        "missed": graph - hit,
        "hit": hit,
    }


def tables(rows):
    totals = {}
    pairs = []
    miss = []
    choice = []
    errors = []
    for g, n in grade.old.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        subset = [r for r in seq if r["missing_count"]]
        if len(seq) != n or len(subset) != {"all": 118, "unseen": 58, "novel": 30}[g]:
            raise ValueError("Population mismatch")
        for a in (*sel.ARMS, *sel.MODES, "union"):
            totals[g, a] = {
                "group": g,
                "arm": a,
                "n": n,
                **{m: sum(z["outputs"][a][m] for z in seq) for m in METRICS},
            }
            miss.append(
                {
                    "group": g,
                    "arm": a,
                    "n": len(subset),
                    **{m: sum(r["outputs"][a][m] for r in subset) for m in METRICS},
                }
            )
        for k in sel.MODES:
            choice.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    **{a: sum(r["select"][k] == a for r in seq) for a in sel.ARMS},
                }
            )
            errors.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    **partition(seq, k),
                    "same": sum(z["distinct"] == 1 for z in seq),
                    "distinct": sum(z["distinct"] for z in seq),
                    "changed": sum(
                        z["select"][k] != z["select"]["structure"] for z in seq
                    ),
                }
            )
        for a, b in PAIRS:
            diff = [
                [z["outputs"][a][m] - z["outputs"][b][m] for m in METRICS] for z in seq
            ]
            pairs.extend(
                {"group": g, "arm": a, "control": b, **t}
                for t in grade.intervals(seq, METRICS, diff)
            )
    return {
        "degree_selection_" + k + ".csv": v
        for k, v in (
            ("scores", list(totals.values())),
            ("pairs", pairs),
            ("missing", miss),
            ("choices", choice),
            ("errors", errors),
        )
    }


def run(root, archive, full, published):
    info = read(root / sel.STUDY / "protocol.json")
    if (
        info["code"] != digest(Path(sel.__file__))
        or info["archives"] != sel.ARCHIVES
        or info["spec"] != digest(sel.SPEC)
    ):
        raise ValueError("Selection drift")
    for m in (grade, grade.original):
        cfg = read(root / m.STUDY / "protocol.json")
        if cfg["paired"] != info["paired"] or cfg["code"] != digest(Path(m.__file__)):
            raise ValueError("Grade drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": info["spec"],
        "paired": info["paired"],
        "archives": {sel.STUDY: archive, **HISTORY},
        "modules": [
            digest(Path(v.__file__)) for v in (sel, sel.store, grade, grade.original)
        ],
    }
    if full:
        sel.store.old.base.check(root / STUDY, "first")
    sel.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: join(items, sig),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

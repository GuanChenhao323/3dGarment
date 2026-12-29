"""Locate changed initial assignments, and replay T1 at the solved coordinates."""

import argparse
from pathlib import Path

from free_boundary_lengths import restore
from predict_stitch_program import digest, read

from experiments.structure import evaluate_feedback as check
from sewable.eval import metrics
from sewable.gen.stitch_program import compact

src = check.source
STUDY = "feedback_trace"
SPEC = Path("docs/feedback-trace.md")
ARCHIVES = {
    check.STUDY: "6adabb21b2da68e597588e445b94e8a140995a436c43fec59d2a9bde1e73596d",
    **{k: v for k, v in check.ARCHIVES.items() if k != "height_draw"},
}


def parsed(obj):
    return src.parse_output(compact(obj), "geometry")[0]


def failures(q):
    return sorted([list(key) for key in src.audit.failures(q)], key=compact)


def swap(designs, gt, scores, m, event):
    a, b = designs["coupled"], designs[m]
    mp = {k: metrics.match_panels(p, gt)["pairs"] for k, p in (("coupled", a), (m, b))}
    if set(a.panels) != set(b.panels):
        raise ValueError("Lost panel")
    dest = {k: {x: y for x, y, _ in v} for k, v in mp.items()}
    moved = sum(dest[m][x] != y for x, y in dest["coupled"].items())
    rows = []
    for edge in ("coupled", m):
        for panel in ("coupled", m):
            hits = metrics.stitch_f1(designs[edge], gt, matching={"pairs": mp[panel]})[
                "tp"
            ]
            complete = int(hits == len(gt.stitches) == len(a.stitches))
            score = scores[edge]["raw"]
            if edge == panel and (
                hits != score["matched"] or complete != score["complete"]
            ):
                raise ValueError("Wrong initial assignment")
            rows.append(
                {
                    "event": event,
                    "model": m,
                    "panel": panel,
                    "edge": edge,
                    "moved": moved,
                    "hits": hits,
                    "complete": complete,
                    "predicted": len(a.stitches),
                    "target": len(gt.stitches),
                    "baseline_full_rule": scores["coupled"]["raw"]["full_rule"],
                }
            )
    return rows


def evaluate(items, sig, ref):
    row, hist, old = items
    if (
        any(row["input"][k] != sig[k] for k in (src.STUDY, src.draw.STUDY))
        or row["novel"] != hist["novel"]
    ):
        raise ValueError("Different inputs")
    if not row["novel"]:
        return {"novel": 0}
    gt = src.audit.reference(ref)[0]
    g = src.supplied(ref)[0]
    result = {"novel": 1, "changes": [], "target": failures(parsed(g))}
    for arm in check.stats.ARMS:
        key = "image" if arm == "autonomous" else "declared"
        records = {
            "coupled": check.entry(
                old if key == "image" else hist["generated"], "coupled_" + key
            ),
            **row[arm],
        }
        scores = row["scores"][arm]
        cuts = result[arm] = {}
        designs = {}
        for m, r in records.items():
            p = designs[m] = parsed(r["drawing"]["geometry"])
            step = r["solutions"][key]
            if step["status"] != "ok":
                raise ValueError("Expected solved design")
            q = restore(p, **step["step"])
            cuts[m] = failures(q)
            if int(bool(cuts[m])) != scores[m]["final"]["t1_fail"]:
                raise ValueError("Different cut grade")
        for m in check.train.MODES:
            a, b = (scores[name]["raw"] for name in ("coupled", m))
            if key == "image" and a["complete"] and not b["complete"]:
                result["changes"].extend(swap(designs, gt, scores, m, "loss"))
            if (
                key == "declared"
                and scores[m]["final"]["joint"]
                and not scores["coupled"]["final"]["joint"]
            ):
                result["changes"].extend(swap(designs, gt, scores, m, "gain"))
    return result


def summary(seq, arm, model, base, kind):
    totals = dict.fromkeys(
        (
            "designs",
            "panels",
            "defects",
            "same_design",
            "same_panel",
            "same_defect",
            "baseline_designs",
            "baseline_panels",
            "baseline_defects",
        ),
        0,
    )
    for row in seq:

        def subset(m, row=row):
            data = row["target"] if m == "target" else row[arm][m]
            return {tuple(z) for z in data if kind == "all" or z[1] == kind}

        a, b = subset(model), subset(base)
        x, y = ({z[0] for z in v} for v in (a, b))
        for k, v in zip(
            totals,
            (
                bool(x),
                len(x),
                len(a),
                bool(x and y),
                len(x & y),
                len(a & b),
                bool(y),
                len(y),
                len(b),
            ),
            strict=True,
        ):
            totals[k] += v
    return {
        "arm": arm,
        "model": model,
        "base": base,
        "check": kind,
        "n": len(seq),
        **totals,
    }


def cut_totals(seq):
    totals = []
    for arm in check.stats.ARMS:
        kinds = sorted(
            {
                z[1]
                for r in seq
                for lst in list(r[arm].values()) + [r["target"]]
                for z in lst
            }
        )
        for model in check.stats.MODES:
            for b in ("coupled", "target") if arm == "supplied" else ("coupled",):
                for k in ("all", *kinds):
                    totals.append(summary(seq, arm, model, b, k))
    return totals


def tables(rows):
    seq = [r for r in rows if r["novel"]]
    if len(rows) != 500 or len(seq) != 42:
        raise ValueError("Count")
    changes = sorted([x for r in seq for x in r["changes"]], key=compact)
    if len(changes) != 16:
        raise ValueError("Changed paired effects")
    totals = cut_totals(seq)
    pooled = []
    for event in ("gain", "loss"):
        for panels in (0, 1):
            for edges in (0, 1):
                sub = [
                    z
                    for z in changes
                    if z["event"] == event
                    and int(z["panel"] != "coupled") == panels
                    and int(z["edge"] != "coupled") == edges
                ]
                if len(sub) != 2:
                    raise ValueError("Missing contrasts")
                pooled.append(
                    {
                        "event": event,
                        "new_panels": panels,
                        "new_edges": edges,
                        "comparisons": len(sub),
                        "matched": sum(x["hits"] for x in sub),
                        "complete": sum(x["complete"] for x in sub),
                        "changed_panels": sum(x["moved"] for x in sub),
                        "baseline_program": sum(x["baseline_full_rule"] for x in sub),
                    }
                )
    return {"feedback_cut_trace.csv": totals, "feedback_map_trace.csv": pooled}


def run(root, paired, refs, full, published):
    cfg = read(root / check.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(check.__file__))
        or cfg["refs"] != digest(refs)
        or cfg["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Wrong archive")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "metrics": digest(Path(metrics.__file__)),
        "helpers": check.signature(("free_boundary_lengths", "guard_cut_geometry")),
    }
    if full:
        src.store.old.base.check(root / STUDY, "first")
    pop = src.store.old.cohort(paired, refs)
    src.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)

    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

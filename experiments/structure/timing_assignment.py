"""Separate conflicts at panel and edge assignment in the timing experiment."""

import argparse
from pathlib import Path

from edge_assignment_gap import inspect
from match_witness import BUDGET, EPS
from score_stitch_program import parse_output, reference

from experiments.structure import audit_novel_counts as old
from experiments.structure import closure_timing as src
from experiments.structure import draw_novel_counts as model
from sewable.eval import metrics
from sewable.gen.stitch_program import compact

SPEC = Path("docs/timing-assignment.md")
STUDY = "timing_assignment"
ARCHIVES = {
    "timing_rematch": "f182b8c10b28c88402fcec81788f05a7e2baf8d78fe57453e93d8e19281c3327",
    src.STUDY: "564448a33ddd1559bd785abc364a988fac40732fd533a6b8433217234ec77b30",
    "boundary_swaps": src.ARCHIVES["boundary_swaps"],
}
ARMS = ("late", "full")
REASONS = ("complete", "limited", "tied", "panel", "edge", "both")


def classify(z):
    if z["limited"]:
        return "limited"
    a, b = z["panel_gap"] > EPS, z["edge_gap"] > EPS
    return ("both" if b else "panel") if a else ("edge" if b else "tied")


def panel_map(table):
    panels = {}
    for a, b in table:
        if panels.setdefault(a[0], b[0]) != b[0]:
            raise ValueError("Split panel")
    if len(set(panels.values())) != len(panels):
        raise ValueError("Merged panels")
    return panels


def diagnose(p, gt, panels, grade):
    n = len(p.stitches)
    if (
        not n
        or len(gt.stitches) != n
        or set(panels) != set(p.panels)
        or set(panels.values()) != set(gt.panels)
    ):
        raise ValueError("Need exact panel slots")
    pinned = metrics.stitch_f1(
        p, gt, matching={"pairs": [(k, v, None) for k, v in panels.items()]}
    )["tp"]
    if grade["complete"]:
        return {
            "reason": "complete",
            "pinned": int(pinned == n),
            "fixed_hits": pinned,
            "counts": n,
            "matched": n,
            "panel_large": 0,
            "edge_large": 0,
        }
    z = inspect(p, gt)
    if z["matched"] != grade["matched"] or z["matched"] >= n:
        raise ValueError("Different initial assignment")
    return {
        "reason": classify(z),
        "pinned": int(pinned == n),
        "fixed_hits": pinned,
        "counts": n,
        "matched": z["matched"],
        "proof": z,
        **{
            k + "_large": int(not z["limited"] and z[k + "_gap"] > BUDGET + EPS)
            for k in ("panel", "edge")
        },
    }


def evaluate(items, sig, ref, pilot):
    prior, row, swap = items
    if (
        prior["input"][0] != sig[1]
        or row["input"][1] != sig[2]
        or prior["eligible"] != row["eligible"]
    ):
        raise ValueError("Wrong parent")
    if not row["eligible"]:
        return {"eligible": 0}
    table = panel_map(swap["results"]["image"]["witness"])
    gt = reference(ref)[0]
    res = {}
    for k in ARMS:
        d = src.entry(row, k)["drawing"]
        p = parse_output(compact(d["geometry"]), "geometry")[0]
        grade = prior["scores"][k]
        if pilot and metrics.stitch_f1(p, gt)["tp"] != grade["matched"]:
            raise ValueError("Pilot mismatch")
        res[k] = diagnose(p, gt, table, grade)
    return {
        **{k: prior[k] for k in ("eligible", "miss", "gain")},
        "lost": int(prior["gain"] and not prior["scores"]["full"]["complete"]),
        "results": res,
    }


def tables(rows):
    totals = []
    transitions = []
    for group, n in (("eligible", 177), ("miss", 59), ("gain", 57), ("lost", 32)):
        sub = [r["results"] for r in rows if r.get(group)]
        if len(sub) != n:
            raise ValueError("Group mismatch")
        head = {"group": group, "n": n}
        for k in ARMS:
            z = [t[k] for t in sub]
            counts = {m: sum(t["reason"] == m for t in z) for m in REASONS}
            if sum(counts.values()) != n:
                raise ValueError("Unknown category")
            totals.append(
                {
                    **head,
                    "arm": k,
                    **counts,
                    **{
                        m: sum(t[m] for t in z)
                        for m in (
                            "panel_large",
                            "edge_large",
                            "counts",
                            "matched",
                            "fixed_hits",
                            "pinned",
                        )
                    },
                    "gains": sum(t["pinned"] and t["reason"] != "complete" for t in z),
                    "losses": sum(
                        not t["pinned"] and t["reason"] == "complete" for t in z
                    ),
                }
            )
        for a in REASONS:
            for b in REASONS:
                count = sum(
                    r["late"]["reason"] == a and r["full"]["reason"] == b for r in sub
                )
                if count:
                    transitions.append({**head, "late": a, "full": b, "designs": count})
    return {"timing_assignment.csv": totals, "timing_assignment_pairs.csv": transitions}


def run(root, paired, refs, published):
    old.private(root)
    cohort = old.cohort(paired, refs)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "paired": old.digest(paired / "paired.json"),
        "refs": old.digest(refs),
        "match": old.digest(Path(model.match.__file__)),
        "metrics": old.digest(Path(metrics.__file__)),
        "helpers": model.signature(("edge_assignment_gap", "match_witness")),
        "source": old.digest(Path(src.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(path, f, i) for path, f in arc]
            z = evaluate(items, sig, cohort[i - 1], i <= 8)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

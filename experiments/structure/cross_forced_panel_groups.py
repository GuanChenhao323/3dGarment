"""How much can one insertion address beyond the five archived proposals?"""

import argparse
from pathlib import Path

from check_plan_evidence import render
from predict_stitch_program import digest, read

from experiments.structure import grade_forced_panel_groups as grade
from experiments.structure import grade_graph_proposals as prior

pred = grade.pred
store = pred.store.old
FIVE = "98fac4fdbe82a81b4e94cf353f76c217b03bbc7db4d1aa2d51156e74c7242f45"


def scope(h, events, order):
    if (
        h["ref_split"]
        or h["blocks"] != len(events)
        or sum(n for _, n, _ in events) != h["co_absent"]
    ):
        raise ValueError("Inconsistent groups")
    ranks = pred.ranking.find(order, events)
    if not events:
        label = "exact" if h["roster"] else "no_block"
    elif min(ranks) > 3:
        label = "outside"
    elif h["missing_panels"] != events[0][1] or len(events) > 1:
        label = "more_missing"
    elif h["extras"]:
        label = "replace"
    else:
        label = "insert"
    return label, ranks


def summarize(rows, after):
    records = []
    for g in ("all", "unseen", "novel", "missing"):
        subset = [r for r in rows if g == "all" or r[0][g]]
        for m in (
            ("incidence", "oriented", "exact", "named") if after else ("incidence",)
        ):
            for label in ("height", "other_five", "uncovered"):
                pairs = [
                    (kind, ranks, z)
                    for a, b, kind, ranks, z in subset
                    if (
                        "height"
                        if a["scores"]["height"][m]
                        else "other_five"
                        if b["results"]["any"][m]
                        else "uncovered"
                    )
                    == label
                ]
                rec = {
                    "group": g,
                    "metric": m,
                    "available": label,
                    "n": len(pairs),
                    **{
                        k: sum(kind == k for kind, _, _ in pairs)
                        for k in (
                            "exact",
                            "no_block",
                            "outside",
                            "more_missing",
                            "replace",
                            "insert",
                        )
                    },
                    "first": sum(1 in ranks for _, ranks, _ in pairs),
                    "three": sum(any(i <= 3 for i in ranks) for _, ranks, _ in pairs),
                }
                if after:
                    for k in (1, 2, 3):
                        rec["prefix" + str(k)] = sum(
                            grade.prefix(z, k)[m] for _, _, z in pairs
                        )
                    for hit, tag in ((1, "via_hit"), (0, "via_other")):
                        rec[tag] = sum(
                            any(v["hit"] == hit and v[m] for v in z["choices"])
                            for _, _, z in pairs
                        )
                records.append(rec)
    return records


def run(root, receipt, full, published):
    store.private(root)
    raw = pred.pred.base.STUDY
    src = pred.pred.STUDY
    old = grade.previous.STUDY
    models = prior.STUDY
    stages = {raw: pred.pred.CONTROL, src: pred.DRAW, old: grade.GRADE, models: FIVE}
    if receipt:
        stages[grade.STUDY] = receipt
    sealed = {k: store.bind(root / k, v) for k, v in stages.items()}
    cfg = {k: read(root / k / "protocol.json") for k in stages}
    modules = {old: grade.previous, models: prior}
    if receipt:
        modules[grade.STUDY] = grade
    for k, mod in modules.items():
        if digest(Path(mod.__file__)) != cfg[k]["code"] or any(
            cfg[k][j] != cfg[old][j] for j in ("paired", "refs")
        ):
            raise ValueError("Unpaired scores")
    rows = []
    for i in range(1, 501 if full else 9):
        name = f"case_{i:03d}.json"
        items = {k: store.checked(root / k, v, i) for k, v in sealed.items()}
        a, b = items[old], items[models]
        z = items.get(grade.STUDY)
        for k in (old, models, *([grade.STUDY] if z else [])):
            if items[k]["input"][raw] != sealed[raw][name] or any(
                items[k][m] != a[m] for m in ("unseen", "novel", "group")
            ):
                raise ValueError("Different plans")
        h = a["scores"]["height"]
        if (
            any(h[m] != b["results"]["height"][m] for m in prior.FIELDS)
            or a["input"][src] != sealed[src][name]
        ):
            raise ValueError("Different baseline")
        order = pred.ranking.rank(
            cfg[src]["groups"],
            cfg[src]["keys"],
            items[raw]["plans"]["height"]["picks"],
            items[src]["odds"],
            True,
        )
        kind, ranks = scope(h, a["events"]["height"], order)
        if z and (
            z["input"][old] != sealed[old][name]
            or z["missing"] != a["missing"]
            or [v["hit"] for v in z["choices"]] != [int(j in ranks) for j in (1, 2, 3)]
        ):
            raise ValueError("Different candidates")
        rows.append((a, b, kind, ranks, z))
    output = render(summarize(rows, bool(receipt)))
    report = Path("reports") / (
        "forced_panel_overlap.csv" if receipt else "forced_panel_scope.csv"
    )
    if full and published and report.read_bytes() != output:
        raise ValueError("Published counts changed")
    print(output.decode("ascii"), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

"""Summarize all predictions without conflating independent lengths with panels."""

from predict_edge_balance import METHODS


def gate(by):
    z = by["emitted"]
    return int(
        z["full"] > max(by[k]["full"] for k in ("blind", "shift"))
        and z["hit"] > by["blind"]["hit"]
        and z["blocked"] < by["raw"]["blocked"]
    )


def tables(rows):
    if [v["rank"] for v in rows] != list(range(1, 501)):
        raise ValueError("Wrong cohort")
    records = [v for row in rows for v in row["items"]]
    header = {
        "n": len(rows),
        "rejected": sum(row["rejected"] for row in rows),
        "complete": sum(row["complete"] for row in rows),
        "predicted": sum(row["predicted"] for row in rows),
        "floored": sum(row["floored"] for row in rows),
        "matched": len(records),
        "shifted": sum(v["shifted"] for v in records),
        "different": sum(v["different"] for v in records),
    }
    if (
        header["rejected"] != 32
        or header["complete"] != 126
        or header["matched"] != 7632
        or sum(v["role"] for v in records) != 7006
        or sum(v["correct"] for v in records) != 6557
    ):
        raise ValueError("Changed mapping")
    scores = {}
    details = []
    pairs = []
    full = {}
    for m in METHODS:
        full[m] = [
            int(row["complete"] and all(v["scores"][m]["hit"] for v in row["items"]))
            for row in rows
        ]
        scores[m] = {
            "method": m,
            **header,
            "full": sum(full[m]),
            "any_blocked": sum(
                any(v["scores"][m]["blocked"] for v in r["items"]) for r in rows
            ),
            "complete_blocked": sum(
                r["complete"] and any(v["scores"][m]["blocked"] for v in r["items"])
                for r in rows
            ),
        }
        for tag in (
            "all",
            "seam_equal",
            "ease",
            "gather",
            "nondefault",
            "different",
            "wrong_role",
            "wrong_amount",
            "correct",
        ):
            items = [v["scores"][m] for v in records if tag in v["tags"]]
            z = {
                "hit": sum(x["hit"] for x in items),
                "blocked": sum(x["blocked"] for x in items),
                "mae_um": round(500 * sum(x["error"] for x in items) / len(items))
                if items
                else 0,
            }
            details.append({"support": tag, "method": m, "matched": len(items), **z})
            if tag == "all":
                scores[m].update(z)
    for m in METHODS:
        if m == "emitted":
            continue
        d = [a - b for a, b in zip(full["emitted"], full[m], strict=True)]
        e = [v["scores"]["emitted"]["hit"] - v["scores"][m]["hit"] for v in records]
        pairs.append(
            {
                "control": m,
                "gain": d.count(1),
                "loss": d.count(-1),
                "hit_gain": e.count(1),
                "hit_loss": e.count(-1),
            }
        )
    return {
        "edge_balance_scores.csv": list(scores.values()),
        "edge_balance_details.csv": details,
        "edge_balance_pairs.csv": pairs,
        "edge_balance_gate.csv": [{"realize": gate(scores)}],
    }

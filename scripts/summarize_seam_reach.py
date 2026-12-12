"""Reproduce the directed repair ceiling from published counts. No model required."""

import csv
from collections import Counter
from pathlib import Path


def read(folder, name):
    with (folder / f"generated_{name}_453.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if [x["rank"] for x in rows] != list(map(str, range(1, 454))):
        raise ValueError("Unexpected cohort or order")
    return rows


def summarize(folder):
    counts = Counter()
    for row, topology, pairs in zip(
        *(read(folder, key) for key in ("reach", "novelty", "correspondence")),
        strict=True,
    ):
        k = {key: int(v) for key, v in row.items() if key not in ("rank", "status")}
        valid = row["status"] == "ok"
        complete = k["complete"]
        if not (
            row["status"] == topology["status"] == pairs["status"]
            and complete == int(topology["complete"])
            and k["matched"] == int(pairs["base_matches"] or 0)
            and 0 <= k["impossible"] <= k["failed"] <= k["over"] <= k["matched"]
            and k["unresolved"] == k["failed"] - k["impossible"]
            and k["directed_complete"] == (complete and not k["failed"])
            and k["ceiling"] == (complete and not k["impossible"])
            and k["strict"] == complete * k["t2"]
            and (valid or not any(k.values()))
        ):
            raise ValueError(f"Inconsistent counts at row {row['rank']}")
        counts.update(k)
        counts[row["status"]] += 1
        counts["different_decisions"] += k["strict"] != k["directed_complete"]
        if int(topology["same_exact"]):
            for key in ("complete", "directed_complete", "ceiling"):
                counts["exact_" + key] += k[key]
                if not int(topology["exact"]):
                    counts["unseen_exact_" + key] += k[key]
    return dict(counts)


if __name__ == "__main__":
    print(summarize(Path(__file__).resolve().parents[1] / "reports"))

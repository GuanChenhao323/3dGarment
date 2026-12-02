"""Pair single-view and full-surface decisions on the same target drape."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from edit_matched_cap_intents import read
from score_continuous_fullness_edits import editing_functions, grade_tasks


def table(path, fields):
    result = {}
    with path.open() as stream:
        for r in csv.DictReader(stream):
            key = tuple(r[k] for k in fields)
            if key in result:
                raise ValueError("Duplicate observation")
            result[key] = r
    return result


def run(a):
    a.references = a.root / "references"
    front = table(a.front, ("cohort", "design", "ratio", "repeat", "region", "method"))
    if len(front) != 320:
        raise ValueError("Incomplete depth cohort")
    seen = set()
    for cohort, directory, path in (
        ("original", "field_interior_replay", a.first),
        ("replication", "midpoint_replication/fields", a.second),
    ):
        a.fields = a.root / directory
        fields = table(
            path, ("design", "ratio", "observation", "probe_library", "method")
        )
        ids = read(a.fields / "protocol.json")["cases"]
        if len(fields) != 320 or len(set(ids)) != 4 or seen.intersection(ids):
            raise ValueError("Incomplete or overlapping mesh cohort")
        seen.update(ids)
        for rank, gid in enumerate(ids, 1):
            execute, target, _ = editing_functions(a, gid)
            for ratio in (1.0, 1.05, 1.10, 1.15, 1.20):
                for i in range(2):
                    key = (str(rank), str(ratio), str(i))
                    for method in ("mean", "cross"):
                        for region in ("whole", "sleeves"):
                            r = front[(cohort,) + key + (region, method)]
                            yield {
                                "cohort": cohort,
                                "design": rank,
                                "ratio": ratio,
                                "repeat": i,
                                "method": "front_" + region + "_" + method,
                                "choice": r["choice"],
                                "joint": int(r["joint"]),
                            }
                        libraries = [
                            fields[key + (str(j), "continuous_linear_" + method)][
                                "choice"
                            ]
                            for j in range(2)
                        ]
                        value = (
                            mean(float(v) for v in libraries)
                            if all(libraries)
                            else None
                        )
                        yield {
                            "cohort": cohort,
                            "design": rank,
                            "ratio": ratio,
                            "repeat": i,
                            "method": "full_" + method,
                            "choice": value,
                            "joint": int(
                                grade_tasks(execute, target, value, ratio)["joint"]
                            ),
                        }
                    for baseline, value in (("constant", 1.1), ("supplied", ratio)):
                        yield {
                            "cohort": cohort,
                            "design": rank,
                            "ratio": ratio,
                            "repeat": i,
                            "method": baseline,
                            "choice": value,
                            "joint": int(
                                grade_tasks(execute, target, value, ratio)["joint"]
                            ),
                        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "first", "second", "front", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = list(run(a))
    if len(rows) != 640:
        raise ValueError("Incomplete paired decisions")
    with a.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)

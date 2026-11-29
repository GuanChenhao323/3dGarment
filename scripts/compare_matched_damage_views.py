"""Compare actions on the identical seams that retain each error role in both views."""

import argparse
from collections import Counter
from pathlib import Path

from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read


def indexed(rows):
    out = {
        tuple(map(tuple, k)): (kind, bad, pred, same, flag)
        for k, kind, bad, pred, same, flag in rows
    }
    if len(out) != len(rows):
        raise ValueError("Duplicate stitch identity")
    return out


def run(a):
    dirs = [a.sparse, a.broad]
    docs = [read(d / "summary.json") for d in dirs]
    ids = set(docs[0]["designs"])
    if not ids or ids != set(docs[1]["designs"]):
        raise ValueError("The frozen design rosters must match")
    cases = {}
    totals = {}
    for gid in sorted(ids):
        f = gid.split(":")[0].split("__")[-1] + ".json"
        records = [read(d / f) for d in dirs]
        if (
            any(r["id"] != gid for r in records)
            or records[0]["arms"].keys() != records[1]["arms"].keys()
        ):
            raise ValueError("Different record or controls")
        cases[gid] = {}
        for name in records[0]["arms"]:
            left, right = [indexed(r["arms"][name]["seams"]) for r in records]
            if left.keys() != right.keys() or any(
                left[k][0] != right[k][0] for k in left
            ):
                raise ValueError("Original program seams differ across views")
            counts = Counter()
            for k, (kind, bad, *_) in left.items():
                if right[k][1] != bad:
                    continue
                if kind == "seam_equal" and bad:
                    role = "broken_equal"
                elif kind == "gather" and not bad:
                    role = "intact_gather"
                else:
                    continue
                counts[role] += 1
                for tag, (_, _, pred, same, flag) in zip(
                    ("sparse", "broad"), (left[k], right[k])
                ):
                    counts[tag + "_" + role + "_failed"] += int(
                        not (same and flag == bad)
                    )
                    counts[tag + "_" + role + "_opposite"] += int(
                        pred == ("gather" if bad else "seam_equal")
                    )
            both = bool(counts["broken_equal"] and counts["intact_gather"])
            passed = [
                both
                and not (
                    counts[t + "_intact_gather_failed"]
                    or counts[t + "_broken_equal_failed"]
                )
                for t in ("sparse", "broad")
            ]
            counts.update(
                {
                    "eligible_garments": int(both),
                    "both_pass": int(all(passed)),
                    "sparse_only": int(passed == [True, False]),
                    "broad_only": int(passed == [False, True]),
                    "both_fail": int(both and not any(passed)),
                }
            )
            totals.setdefault(name, Counter()).update(counts)
            cases[gid][name] = dict(counts)
    record_json(
        a.out,
        {
            "source": digest(Path(__file__)),
            "inputs": [digest(d / "summary.json") for d in dirs],
            "designs": len(ids),
            "counts": totals,
            "cases": cases,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("sparse", "broad", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    run(p.parse_args())

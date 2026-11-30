"""Compare both cuff readings on the identical ordered pairs of independent seeds."""
import argparse
import csv
from itertools import permutations
import sys


def score(rows):
    lookup = {(r["body"], r["name"], int(r["seed"])): r for r in rows}
    for body in sorted({r["body"] for r in rows}):
        for field in ("original_cuff_mm", "candidate_cuff_mm"):
            for method in ("native", "decoded", "swapped", "common"):
                available = hits = 0
                errors = []
                for seed, ref_seed in permutations((101, 211, 307), 2):
                    a, b = [lookup[body, "target"+tag, ref_seed] for tag in "AB"]
                    for tag in "AB":
                        other = "B" if tag == "A" else "A"
                        name = {"native":"target"+tag, "decoded":"decoded"+tag,
                                "swapped":"decoded"+other, "common":"geometryOnly"}[method]
                        query = lookup[body, name, seed]
                        if field == "candidate_cuff_mm" and any(int(r["valid"]) == 0 for r in (a,b,query)):
                            continue
                        da, db = [abs(float(r[field])-float(query[field])) for r in (a,b)]
                        right, wrong = (da, db) if tag == "A" else (db, da)
                        available += 1
                        hits += right < wrong
                        errors.append(right)
                yield body, field, method, 12, available, hits, sum(errors)/available if available else ""


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=argparse.FileType("r"))
    args = p.parse_args()
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(("body","height","method","planned","available","hits","MAE_mm"))
    w.writerows(score(list(csv.DictReader(args.csv))))

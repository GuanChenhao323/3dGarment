"""Match the generator and geometric classification controls on the same frozen garments."""

import argparse
import csv
from pathlib import Path

ARMS = ("clean", "pert", "sparse")
METHODS = ("operator_only", "frozen_v2", "paper_ruler", "invariant")


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def extract(a):
    rows = []
    meta = {}
    for r in read(a.audit / "scores.csv"):
        if r["method"] not in METHODS[:3]:
            continue
        if r["trained"] != "0":
            raise ValueError("Validation design appeared in fine-tuning")
        source = r["left_source"] + r["right_source"]
        flags = (r["left_flag"], r["right_flag"])
        truth = (r["left_source"], r["right_source"])
        selected = "".join(flags) if all(flags) else ""
        miss = sum(t == "1" and s == "0" for t, s in zip(truth, flags, strict=True))
        false = sum(t == "0" and s == "1" for t, s in zip(truth, flags, strict=True))
        rows.append(
            {
                "rank": r["rank"],
                "arm": r["arm"],
                "method": r["method"],
                "source": source,
                "selected": selected,
                "in_range": r["registered_range"],
                "both": r["both"],
                "abstained": r["abstained"],
                "miss": miss,
                "false": false,
            }
        )
        key = (r["arm"], r["rank"])
        value = (source, r["registered_range"])
        if meta.setdefault(key, value) != value:
            raise ValueError("Source changed within the audit")
    for r in read(a.geometry / "scores.csv"):
        if r["method"] != "invariant":
            continue
        source, reg = meta[r["arm"], r["rank"]]
        if source != r["source"]:
            raise ValueError("Geometry baseline has a different reference")
        rows.append(
            {
                "rank": r["rank"],
                "arm": r["arm"],
                "method": "invariant",
                "source": source,
                "selected": r["selected"],
                "in_range": reg,
                "both": r["both"],
                "abstained": r["abstained"],
                "miss": r["missed_gather"],
                "false": r["false_gather"],
            }
        )
    verify(rows)
    with a.out.open("x", newline="", encoding="utf8") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def verify(rows):
    keyed = {(r["arm"], int(r["rank"]), r["method"]): r for r in rows}
    ranks = sorted({k[1] for k in keyed})
    if (
        len(rows) != len(keyed)
        or len(ranks) != 154
        or set(keyed) != {(a, i, m) for a in ARMS for i in ranks for m in METHODS}
    ):
        raise ValueError("Expected paired outputs for all 154 designs")
    for (arm, i, m), r in keyed.items():
        s = r["source"]
        p = r["selected"]
        if (
            s not in ("00", "01", "10", "11")
            or p not in ("", "00", "01", "10", "11")
            or r["in_range"] not in ("0", "1")
        ):
            raise ValueError("Invalid source or prediction")
        ref = keyed["clean", i, "operator_only"]
        if (s, r["in_range"]) != (ref["source"], ref["in_range"]):
            raise ValueError("Truth changed between arms or methods")
        if int(r["both"]) != int(s == p) or int(r["abstained"]) != int(not p):
            raise ValueError("Incorrect success or abstention flag")
        if p:
            miss = sum(x == "1" and y == "0" for x, y in zip(s, p, strict=True))
            false = sum(x == "0" and y == "1" for x, y in zip(s, p, strict=True))
            if (int(r["miss"]), int(r["false"])) != (miss, false):
                raise ValueError("Directional errors differ from labels")
    return keyed, ranks


def report(a):
    keyed, ranks = verify(read(a.table))
    for arm in ARMS:
        for method in METHODS:
            g = [keyed[arm, i, method] for i in ranks]
            print(
                arm,
                method,
                "correct / abstained / missed gathers / false gathers",
                *(
                    sum(int(x[k]) for x in g)
                    for k in ("both", "abstained", "miss", "false")
                ),
            )
        for baseline in ("paper_ruler", "invariant"):
            counts = [0, 0, 0, 0]
            for i in ranks:
                first = int(keyed[arm, i, "operator_only"]["both"])
                other = int(keyed[arm, i, baseline]["both"])
                counts[2 * first + other] += 1
            print(
                arm,
                baseline,
                "neither / comparator only / operator only / both",
                *counts,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="action", required=True)
    ex = s.add_parser("extract")
    for k in ("audit", "geometry", "out"):
        ex.add_argument(k, type=Path)
    rep = s.add_parser("report")
    rep.add_argument("table", type=Path)
    a = p.parse_args()
    (extract if a.action == "extract" else report)(a)

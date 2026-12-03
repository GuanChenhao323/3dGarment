"""Evaluate an extra length bit requested when two receivers decode different reaches."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def evaluate(path):
    indexed = defaultdict(dict)
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            if r["status"] == "scored" and r["scheme"] == "residue":
                key = (r["history"], int(r["rank"]), r["mode"])
                k = (r["prior"], int(r["bits"]))
                if k in indexed[key]:
                    raise ValueError("Duplicate prediction")
                indexed[key][k] = r
    rows = []
    for (h, n, m), lookup in sorted(indexed.items()):
        for b in (4, 5):
            main = lookup["generator_size", b]
            side = lookup["training_rule", b]
            extra = lookup["generator_size", b + 1]
            if int(main["symbol"]) != int(side["symbol"]) or int(extra["symbol"]) % (
                1 << b
            ) != int(main["symbol"]):
                raise ValueError("Messages must be nested and predictor-independent")
            ask = float(main["decoded_mm"]) != float(side["decoded_mm"])
            chosen = extra if ask else main
            data = {"history": h, "rank": n, "mode": m, "bits": b, "ask": int(ask)}
            for name, r in (("base", main), ("adaptive", chosen), ("extra", extra)):
                data[name + "_whole"] = int(r["whole"])
                data[name + "_large"] = int(float(r["reach_error_mm"]) > 30)
                data[name + "_within3"] = int(float(r["reach_error_mm"]) <= 3)
            rows.append(data)
    summaries = []
    for mode in ("intact", "received", "archived"):
        for bits in (4, 5):
            part = [r for r in rows if r["mode"] == mode and r["bits"] == bits]
            n = len(part)
            if n == 0:
                raise ValueError("Empty group")
            asks = sum(r["ask"] for r in part)
            result = {
                "mode": mode,
                "bits": bits,
                "n": n,
                "asks": asks,
                "mean_bits": bits + asks / n,
            }
            for metric in ("whole", "large", "within3"):
                for policy in ("base", "adaptive", "extra"):
                    name = policy + "_" + metric
                    result[name] = sum(r[name] for r in part)
                low = result["base_" + metric]
                result["random_" + metric] = (
                    low + asks * (result["extra_" + metric] - low) / n
                )
            summaries.append(result)
    return rows, summaries


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for k in ("scores", "decisions", "summary"):
        a.add_argument(k, type=Path)
    p = a.parse_args()
    for path, rows in zip((p.decisions, p.summary), evaluate(p.scores), strict=True):
        with path.open("x", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)

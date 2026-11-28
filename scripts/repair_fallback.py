"""Replay a two-attempt repair policy using only the primary solver's acceptance flag."""

import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "fallback", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    with args.primary.open() as p, args.fallback.open() as f, args.out.open("x") as out:
        counts = Counter()
        seen = set()
        for a, b in zip(map(json.loads, p), map(json.loads, f), strict=True):
            if a["id"] != b["id"] or a["id"] in seen:
                raise ValueError("Repair files differ in order or contain duplicate IDs")
            seen.add(a["id"])
            used_fallback = not a.get("accepted", False)
            selected = b if used_fallback else a
            print(json.dumps(dict(selected, used_fallback=used_fallback)), file=out)
            counts["garments"] += 1
            counts["fallback_attempts"] += used_fallback
            counts["joint"] += selected["joint"]
    print(json.dumps(counts))


if __name__ == "__main__":
    main()

"""Measure the value of a source-side flag only where two executable mixed-state plans disagree."""

import argparse
from collections import defaultdict
from pathlib import Path
from summarize_sleeve_material_repair import read, save


def run(a):
    bank = defaultdict(dict)
    for r in read(a.scores):
        if r["method"] in bank[r["rank"]]:
            raise ValueError("Repeated mixed-state action")
        bank[r["rank"]][r["method"]] = r
    if {int(r) for r in bank} != set(range(1, 19)):
        raise ValueError("Incomplete mixed-state cohort")
    out = []
    for rank, methods in bank.items():
        raw = methods["drape_continuous"]
        threshold = methods["drape_plain_tolerance"]
        source = raw["mask"]
        m = raw["selected"]
        t = threshold["selected"]
        if len(m) != 2 or len(t) != 2 or source != threshold["mask"]:
            raise ValueError("Missing source or geometric proposal")
        ask = [x != y for x, y in zip(m, t, strict=True)]
        selected = "".join(source[i] if need else m[i] for i, need in enumerate(ask))
        amounts = tuple(
            float(raw[k]) if bit == "1" else 1.0
            for bit, k in zip(selected, ("left_q", "right_q"), strict=True)
        )
        matched = [
            r
            for r in (raw, threshold)
            if selected == r["selected"]
            and tuple(float(r[k]) for k in ("left_q", "right_q")) == amounts
        ]
        if not matched or len({(r["repair"], r["edit"]) for r in matched}) != 1:
            raise ValueError("The combined decoding needs a new native execution")
        result = matched[0]
        out.append(
            {
                "rank": rank,
                "source": source,
                "asked_left": int(ask[0]),
                "asked_right": int(ask[1]),
                "bits": sum(ask),
                "selected": selected,
                "side_exact": int(selected == source),
                "left_q": amounts[0],
                "right_q": amounts[1],
                "repair": result["repair"],
                "edit": result["edit"],
                "joint": result["joint"],
                "raw_joint": raw["joint"],
                "tolerance_joint": threshold["joint"],
            }
        )
    save(a.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    run(p.parse_args())

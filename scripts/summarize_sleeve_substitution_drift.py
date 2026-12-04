"""Count null-redraft drift and its overlap with failed repairs at the garment level."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from summarize_complete_published_frozen import write


def main(a):
    with a.input.open() as f:
        rows = list(csv.DictReader(f))
    expected = {
        (n, h, v, s)
        for n in range(1, 42)
        for h in ("plain", "gather")
        for v in ("whole", "sleeves", "whole_no_change", "sleeves_no_change")
        for s in (
            ("input",) if v.endswith("no_change") else ("input", "repair", "edit")
        )
    }
    d = {(int(r["rank"]), r["history"], r["variant"], r["stage"]): r for r in rows}
    if set(d) != expected or len(d) != len(rows):
        raise ValueError("Incomplete or repeated registered outcomes")
    out = []
    for v in ("whole", "sleeves"):
        for hset in ("both", "gather", "plain"):
            c = Counter()
            for n, h, vv, s in sorted(expected):
                if vv != v or s != "input" or hset not in (h, "both"):
                    continue
                inc, null, r, e = [
                    d[n, h, x, y]
                    for x, y in (
                        (v, "input"),
                        (v + "_no_change", "input"),
                        (v, "repair"),
                        (v, "edit"),
                    )
                ]
                rp, ep = int(r["full"]), int(e["full"])
                both = rp * ep
                c["designs"] += 1
                for name, row in (
                    ("unchanged", null),
                    ("received", inc),
                    ("repair", r),
                    ("edit", e),
                ):
                    c[name + "_pass"] += int(row["full"])
                    c[name + "_unsupported"] += row["status"] != "scored"
                c["joint"] += both
                c["joint_fail_null_fails"] += (1 - both) * (1 - int(null["full"]))
                c["joint_fail_null_passes"] += (1 - both) * int(null["full"])
                c["joint_pass_null_fails"] += both * (1 - int(null["full"]))
                c["joint_loss_vs_whole"] += (
                    int(d[n, h, "whole", "repair"]["full"])
                    * int(d[n, h, "whole", "edit"]["full"])
                    * (1 - both)
                )
                c["joint_gain_vs_whole"] += (
                    1
                    - int(d[n, h, "whole", "repair"]["full"])
                    * int(d[n, h, "whole", "edit"]["full"])
                ) * both
                for name, row in (("unchanged", null), ("repair", r)):
                    ok = row["status"] == "scored"
                    c[name + "_sleeve_fail"] += ok and not int(row["sleeve_ok"])
                    c[name + "_other_fail"] += ok and not int(row["other_ok"])
                    c[name + "_cap_fail"] += ok and float(row["cap_mm"]) > 3
                    c[name + "_lost_join"] += ok and int(row["lost"]) > 0
            out.append({"variant": v, "history": hset, **c})
    write(a.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("input", "out"):
        p.add_argument(k, type=Path)
    main(p.parse_args())

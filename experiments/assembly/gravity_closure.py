"""Post hoc paired diagnostic of retention and seam closure on S310."""

import argparse
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.assembly.check_gravity_zones import flags
from experiments.assembly.check_gravity_zones import run as verify

SOURCE = "8d3b102f2233797d4a25abe2ada3c84a5fe44fd2ac35af0712ddecd4df5e52ff"


def identify(r, m):
    if "final" not in r:
        return set()
    f = flags(r, m)
    v = r[m]
    tags = {
        k
        for k in ("retained", "fallen", "quality", "primary", "closed", "peak_ok")
        if f[k]
    }
    if f["retained"] and f["fallen"]:
        raise ValueError("Ambiguous support")
    if f["peak_ok"]:
        if f["retained"]:
            tags.add("retained_small")
        if f["fallen"]:
            tags.add("fallen_small")
    if f["primary"]:
        for k, lim in (("gap", 0.1), ("strain", 0.01), ("depth", 1)):
            if v[k] > r["base"][k] + lim:
                tags.add("over_" + k)
    return tags


def tally(rows, m):
    tags = [(identify(a, m), identify(b, m)) for a, b in rows]
    for k in (
        "retained",
        "fallen",
        "primary",
        "quality",
        "peak_ok",
        "retained_small",
        "fallen_small",
        "over_gap",
        "over_strain",
        "over_depth",
        "closed",
    ):
        yield (
            m,
            k,
            sum(k in a for a, b in tags),
            sum(k in b for a, b in tags),
            sum(k in a and k in b for a, b in tags),
        )
    for j, arm in enumerate(("emitted", "procedure")):
        peaks = [
            r[j][m]["peak"]
            for r, t in zip(rows, tags, strict=True)
            if "retained" in t[j]
        ]
        if peaks:
            yield m, arm, "retained_peak_mm", round(min(peaks), 3), round(max(peaks), 3)


def run(root):
    source = root / "gravity_zones"
    if digest(source / "all/done.json") != SOURCE:
        raise ValueError("Expected S310")
    verify(root, False, True)
    rows = [
        tuple(read(source / f"run_{j}_{arm}.json") for arm in ("emitted", "procedure"))
        for j in range(7)
    ]
    print("method metric emitted procedure both_design")
    for m in ("base", "final"):
        for row in tally(rows, m):
            print(*row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))

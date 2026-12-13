"""Recount rule differences ignoring the endpoint order of equal-length operations."""

import argparse
from pathlib import Path

from check_run_transfer import same_role
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_action_lookup import KNOWN, METHODS, report
from predict_stitch_program import digest, record_json
from seam_fragments import signature


def differences(left, right, valid, eligible):
    n = amount = 0
    for a, b in zip(left, right, strict=True):
        if pair(*a[1:3]) != pair(*b[1:3]):
            raise ValueError("Wrong pair")
        if not same_role(a, b):
            n += 1
        elif a[0] != "seam_equal" and a[3] != b[3]:
            n += 1
            amount += 1
    return {
        "disagree": n,
        "amount_only": amount,
        "same_separate": int(valid and not n),
        "eligible_same": int(eligible and valid and not n),
    }


def run(common, projection, grade, out, first):
    names = ("project_common_start", "project_action_lookup", "grade_action_lookup")
    roots = (common, projection, grade)
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[2]["inputs"][1] != hashes[0]
        or meta[2]["inputs"][-1] != hashes[1]
    ):
        raise ValueError("Changed inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**meta[2]["helpers"], **signature(names)},
            "inputs": hashes,
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        c, l, g = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if [g["input"][1], g["input"][-1]] != hh[:2] or l["input"][-1] != hh[0]:
            raise ValueError("Wrong case")
        entries = {m: c["entries"][c["owners"][m]] for m in KNOWN}
        entries.update(l["entries"])
        counts = {}
        for m in METHODS:
            z = g["scores"][m]
            counts[m] = differences(
                entries["separate"]["ops"],
                entries[l["owners"].get(m, m)]["ops"],
                l["stream"] is not None,
                z["eligible"],
            )
            z.update(counts[m])
        record_json(
            out / f, {"rank": i, "input": hh, "source": stamp, "counts": counts}
        )
        files[f] = digest(out / f)
        rows.append(g)
    part = "first" if first else "all"
    finish(out, part, files, report(rows, first))
    for k in ("pairs.csv", "support.csv"):
        if not first and digest(out / part / k) != digest(grade / part / k):
            raise ValueError("Unexpected change to paired outcomes or support")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("common", "projection", "grade", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

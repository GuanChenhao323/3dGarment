"""Attribute impossible single-seam requirements to predictions at their fixed addresses."""

import argparse
from collections import Counter
from pathlib import Path

from audit_contour_orbits import ARMS
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_contact_tables import kind
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

CATEGORIES = (
    "ambiguous",
    "missed",
    "reversed",
    "amount",
    "modal_amount",
    "false_gather",
    "ordinary",
)


def category(op, stitch, pred, ambiguous):
    if ambiguous:
        return "ambiguous"
    if op[0] != "gather":
        return "false_gather" if pred else "ordinary"
    if not pred:
        return "missed"
    if stitch[pred[1]] != op[1]:
        return "reversed"
    return "amount" if kind(op) == "other_gather" else "modal_amount"


def classify(row, e, m):
    stitches = e["drafts"][e["owners"][m]]["geometry"]["stitches"]
    index = {pair(a, b): j for j, (a, b, _) in enumerate(stitches)}
    count = Counter(pair(*t[1:3]) for t in row["ops"])
    if set(count) != set(index) or len(stitches) != len(index):
        raise ValueError("Address mismatch")
    result = {}
    for j in row["values"][m]["single"]:
        op = row["ops"][j]
        key = pair(*op[1:3])
        k = index[key]
        result[key] = category(op, stitches[k], e["rules"][m][k], count[key] > 1)
    return Counter(result.values())


def run(draw, bounds, audit, out, first):
    roots = (draw, bounds, audit)
    data = [read(v / "all/done.json") for v in roots]
    meta = [read(v / "protocol.json") for v in roots]
    sources = [digest(v / "all/done.json") for v in roots]
    for v, d, m in zip(roots, data, meta, strict=True):
        if m["helpers"] != signature(m["helpers"]) or d["source"] != digest(
            v / "protocol.json"
        ):
            raise ValueError("Changed archive")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[1]["sources"] != [*meta[2]["sources"], sources[2]]
        or meta[1]["sources"][0] != sources[0]
    ):
        raise ValueError("Mixed inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "sources": sources,
            "code": digest(Path(__file__)),
            "helpers": signature(
                ("audit_contour_orbits", "bound_contour_orbits", "grade_contact_tables")
            ),
        },
    )
    if not first and read(out / "first/done.json")["source"] != digest(
        out / "protocol.json"
    ):
        raise ValueError("Pilot drift")
    rows = []
    for i in range(113, 501):
        name = f"case_{i:03d}.json"
        d, b, a = [checked(v, z["files"], i) for v, z in zip(roots, data, strict=True)]
        if (
            b["input"] != data[2]["files"][name]
            or a["inputs"][0] != data[0]["files"][name]
        ):
            raise ValueError("Changed input")
        if b["signed"] and b["gathers"] == "other":
            rows.append(
                (bool(b["ambiguous"]), {m: classify(b, d["entry"], m) for m in ARMS})
            )
            if first and len(rows) == 8:
                break
    table = []
    for support, seq in (
        ("other", rows),
        ("unique", [r for r in rows if not r[0]]),
        ("ambiguous", [r for r in rows if r[0]]),
    ):
        if not seq:
            continue
        for m in ARMS:
            counts = [r[1][m] for r in seq]
            for k in CATEGORIES:
                table.append(
                    {
                        "support": support,
                        "n": len(seq),
                        "method": m,
                        "category": k,
                        "blocked": sum(bool(v) for v in counts),
                        "addresses": sum(v[k] for v in counts),
                        "any_case": sum(k in v for v in counts),
                        "only_case": sum(set(v) == {k} for v in counts),
                    }
                )
    finish(out, "first" if first else "all", {}, {"blocks.csv": table})
    print("diagnosed", len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("draw", "bounds", "audit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

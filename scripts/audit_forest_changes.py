"""How many different designs and contour groups account for repeated gains?"""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from repeat_typed_grade import ALL
from seam_fragments import signature

from sewable.gen.stitch_program import compact


def summarize(rows):
    changes = Counter()
    groups = set()
    gains = Counter()
    losses = Counter()
    support = Counter()
    for key, unseen, signs in rows:
        groups.add(key)
        p = signs.count(1)
        q = signs.count(-1)
        gains[key] += p
        losses[key] += q
        changes["mixed"] += int(bool(p and q))
        for tag, i in (("gain", p), ("loss", q)):
            support[tag, i] += 1
            changes[tag + "_unseen"] += int(i > 0 and unseen)
    result = {"designs": len(rows), "groups": len(groups), "mixed": changes["mixed"]}
    for tag, c in (("gain", gains), ("loss", losses)):
        result.update({tag + "_" + str(n): support[tag, n] for n in (1, 2, 3)})
        result[tag + "_cases"] = sum(support[tag, n] for n in (1, 2, 3))
        result[tag + "_groups"] = sum(v > 0 for v in c.values())
        result[tag + "_unseen"] = changes[tag + "_unseen"]
        result[tag + "_events"] = sum(c.values())
    diff = [gains[k] - losses[k] for k in groups]
    result["net_without_best"] = sum(diff) - max(diff)
    return result


def run(root, first, published):
    private(root)
    a = root / "forest_grade"
    b = root / "forest_number_grade"
    m, idx = inputs(a, "all", "grade_bundle_forest")
    t, files = inputs(b, "all", "grade_forest_amount")
    if (
        t["origin"]["forest_grade"] != digest(a / "all/done.json")
        or t["paired"] != m["paired"]
    ):
        raise ValueError("Different cohorts")
    out = root / "forest_overlap"
    out.mkdir(exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "helpers": signature(
            ("grade_bundle_forest", "grade_forest_amount", "direct_gather_mode")
        ),
        "origin": [digest(p / "all/done.json") for p in (a, b)],
    }
    record_json(out / "protocol.json", meta)
    pairs = {}
    for i in PILOT if first else range(1, 501):
        f = checked(a, idx, i)
        g = checked(b, files, i)
        if (
            g["input"]["forest_grade"] != idx[f"case_{i:03d}.json"]
            or g["group"] != f["group"]
        ):
            raise ValueError("Changed pairs")
        for x, y, k in (
            ("forest", "original", "side"),
            ("forest", "original", "possible"),
            ("pair", "original", "possible"),
            ("pair", "median", "possible"),
            ("pair", "local", "possible"),
            ("pair", "product", "possible"),
            ("pair", "product", "named"),
        ):
            delta = []
            for s in ALL:
                z = {**f["runs"][s]["scores"], **g["runs"][s]["scores"]}
                delta.append(z[x][k] - z[y][k])
            pairs.setdefault((x, y, k), []).append(
                (compact(f["group"]), f["unseen"], delta)
            )
    rows = [
        {"method": x, "control": y, "metric": k, **summarize(r)}
        for (x, y, k), r in pairs.items()
    ]
    name = "forestimpact_overlap.csv"
    part = "first" if first else "all"
    if not first:
        inputs(out, "first", Path(__file__).stem)
    if not published:
        finish(out, part, {}, {name: rows})
    inputs(out, part, Path(__file__).stem)
    p = out / part / name
    if (
        p.read_bytes() != render(rows)
        or published
        and render(rows) != Path("reports", name).read_bytes()
    ):
        raise ValueError("Different audit")
    print(name, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

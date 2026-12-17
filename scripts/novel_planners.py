"""Replay five sealed image planners on the completed novel multigraph stratum."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest

SOURCES = {
    "full_incidence": "full_incidence",
    "topology": "grade_conditional_links",
    "grade_degree": "grade_mask_degrees",
    "garments": "verify_conditional_links",
    "garments_degree": "verify_mask_degrees",
}
ARMS = ("joint", "half", "conditional", "weight", "degree")


def evaluate(data, sig):
    r, t, d, b, g = data
    if (
        r["input"][1] != sig["topology"]
        or d["input"][1] != sig["topology"]
        or b["input"][1] != sig["topology"]
        or any(
            g["input"][k] != sig[k] for k in ("grade_degree", "topology", "garments")
        )
    ):
        raise ValueError("Unpaired")
    result = {}
    for k in ARMS:
        old = k in ("joint", "half", "conditional")
        graph = (t if old else d)["results"][k]
        garment = (b if old else g)["scores"][k]
        if k == "joint" and (
            graph["incidence"] != r["totals"]["incidence"]
            or any(
                garment[f] != r["totals"]["separate_" + f]
                for f in ("complete", "verified")
            )
        ):
            raise ValueError("Changed original")
        if (
            not garment["verified"]
            <= garment["complete"]
            <= graph["incidence"]
            <= graph["both"]
            <= graph["valid"]
        ):
            raise ValueError("Inconsistent scores")
        result[k] = {
            **{
                f: graph[f]
                for f in (
                    "valid",
                    "panels",
                    "stitches",
                    "both",
                    "incidence",
                    "oriented",
                    "exact",
                )
            },
            **{f: garment[f] for f in ("complete", "verified")},
        }
    result["any"] = {f: max(v[f] for v in result.values()) for f in result["joint"]}
    return result


def run(root, first, published):
    private(root)
    m = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    for k in ("topology", "grade_degree", "garments"):
        h = digest(root / k / "all/done.json")
        if m["garments_degree"][0]["sources"][k] != h or (
            k == "topology" and m["full_incidence"][0]["sources"][k] != h
        ):
            raise ValueError("Changed source")
    records = []
    for i in range(1, 501):
        ref = checked(root / "full_incidence", m["full_incidence"][1], i)
        if ref["target"] == "seen":
            continue
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in m.items()}
        data = [checked(root / k, f, i) for k, (_, f) in m.items()]
        records.append((i, evaluate(data, sig)))
        if first and len(records) == 4:
            break
    if len(records) != (4 if first else 42):
        raise ValueError("Changed support")
    rows = []
    for tag, group in [
        ("all", records),
        ("early", records[:8]),
        ("prior", records[8:]),
    ]:
        if first and tag != "all":
            continue
        if any((i <= 112) != (j < 8) for j, (i, _) in enumerate(records)):
            raise ValueError("Wrong split")
        for k in (*ARMS, "any"):
            sums = {a: sum(row[k][a] for _, row in group) for a in records[0][1][k]}
            rows.append({"split": tag, "method": k, "n": len(group), **sums})
    raw = render(rows)
    if published and raw != Path("reports/novel_planners.csv").read_bytes():
        raise ValueError("Changed table")
    print(raw.decode(), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

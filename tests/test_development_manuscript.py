"""Cross-check the main manuscript independently against published aggregates."""

import re
from pathlib import Path

from tests.test_plan_evidence_tables import read

PAPER = Path(__file__).resolve().parents[1] / "paper" / "manuscript.md"
TEXT = PAPER.read_text(encoding="utf-8")


def test_policy_table():
    raw = {
        z["method"]: z
        for z in read("paired8_generation_scores")
        if z["support"] == "all" and z["method"].endswith("_raw")
    }
    scores = {**raw, **{z["method"]: z for z in read("paired8_lookup_scores")}}
    assert len(scores) == 9
    for row in TEXT.splitlines():
        if not row.startswith(("| Geometry |", "| Program |")):
            continue
        m, p, *cells = [x.strip() for x in row.strip("|").split("|")]
        z = scores.pop((m + "_" + p).lower())
        assert z["n"] == 500
        assert cells == [str(z[k]) for k in ("t2", "strict", "verified")] + [
            "—" if p == "Raw" else str(z["joint"]),
            *["." + str(z[k]).zfill(6) for k in ("iou_ppm", "f1_ppm")],
        ]
    assert not scores


def test_cross_table():
    row = next(
        z
        for z in read("curvecross_counts")
        if z["method"] == "graph" and z["control"] == "shape"
    )
    for index, label in enumerate(("Shape", "Graph")):
        a, b = [row[f"s{index}{j}"] for j in (0, 1)]
        assert f"| {label} | {a:,} | {b:,} |" in TEXT
    assert row["geometry2"] == 2 and row["assignment2"] == 112


def test_primary_and_secondary():
    gen = [
        r
        for r in read("paired8_generation_contrasts")
        if r["support"] == "all" and r["method"] == "program_predicted"
    ]
    lookup = [
        r
        for r in read("paired8_lookup_pairs")
        if r["support"] == "all" and r["method"] == "program_emitted"
    ]
    for src, ctrl, metric, a, b, lo, hi in (
        (gen, "geometry_raw", "t2", 37, 9, 30000, 82000),
        (gen, "geometry_equal", "t2", 31, 25, -18000, 42000),
        (lookup, "program_equal", "verified", 20, 3, 16000, 54000),
        (lookup, "program_procedure", "verified", 5, 2, -4000, 16000),
        (lookup, "program_procedure", "joint", 6, 0, 4000, 22000),
        (lookup, "geometry_procedure", "verified", 15, 15, -22000, 22000),
    ):
        (z,) = [r for r in src if r["control"] == ctrl and r["metric"] == metric]
        assert (z["higher"], z["lower"], z["lo_ppm"], z["hi_ppm"]) == (a, b, lo, hi)
        assert z["ppm"] == 2000 * (a - b)
    invalid = [
        z for z in read("paired8_generation_capacity") if z["support"] == "unseen"
    ]
    assert len(invalid) == 2 and all(
        z["n"] == 111 and z["complete"] == 0 for z in invalid
    )


def test_transfers():
    t = {z["arm"]: z for z in read("conversion_scores")}
    for k, j in (("geometry_procedure", 62), ("program_emitted", 64)):
        assert t[k]["verified"] == t[k]["retained"] == 76
        assert t[k]["retained_joint"] == j
    e = {r["arm"]: r for r in read("amount_control_scores") if r["support"] == "all"}
    for k in ("minimum", "emitted"):
        assert e[k]["whole"] == e[k]["n"] == 19
        assert f"{e[k]['um'] / 19000:.3f}" in TEXT
    x = {r["arm"]: r for r in read("transfer_assembly")}
    assert [
        x[k]["f239_remote"] for k in ("parent", "edited", "procedure", "reference")
    ] == [3, 3, 21, 13]
    assert all(
        z["frames"] == 240
        and z["converged"]
        and z["seam_max_um"] > 9000
        and z["seam_mean_um"] < 700
        for z in x.values()
    )


def test_relative_links():
    for link in re.findall(r"\]\(([^)]+)\)", TEXT):
        if not link.startswith("https://"):
            assert (PAPER.parent / link.split("#")[0]).is_file()


def test_exemption_controls():
    rows = {v["method"]: v["verified"] for v in read("exempt_scores")}
    assert [rows[k] for k in ("mask", "add_ease", "add_gather", "emitted")] == [
        71,
        75,
        72,
        76,
    ]
    assert "verified 71 designs" in TEXT and "exact two-sided paired p = 0.0625" in TEXT
    v = {r["change"]: r for r in read("exempt_effects") if r["metric"] == "verified"}
    assert v["gain"]["n"] == 5 and v["loss"]["n"] == 0
    assert (v["gain"]["ease"], v["gain"]["gather"]) == (4, 1)

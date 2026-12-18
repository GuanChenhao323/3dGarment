import csv
from pathlib import Path

from assemble_paired_strict import pick
from summarize_paired_strict import ARMS, BINARY, contrasts, gate, labels


def read(key):
    p = (
        Path(__file__).resolve().parents[1]
        / "reports"
        / ("paired_drawing_" + key + ".csv")
    )
    with p.open(encoding="ascii") as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def index(name):
    return {(r["arm"], r["policy"]): r for r in read(name)}


def test_all_paired_scores():
    by = index("scores")
    assert set(by) == {(a, m) for a in ARMS for m in labels(a)}
    for (a, m), v in by.items():
        assert v["n"] == 500 and v["targets"] == 14266
        assert v["rejected"] == (26 if a == "geometry" else 32)
        assert v["initial"] + v["gained"] - v["lost"] == v["matched"]
        assert v["hit"] <= v["matched"] <= v["predicted"]
        assert v["joint"] <= v["clean"] <= min(v["t2"], v["complete"])
        assert v["swaps"] + v["failed"] + v["rejected"] <= 500
        if m.endswith("_10"):
            assert v["past_ten"] == 0
    effects = read("effects")
    assert len(effects) == len(contrasts()) * len(BINARY)
    for r in effects:
        a, b = by[r["arm"], r["policy"]], by[r["control_arm"], r["control"]]
        f = r["metric"]
        assert a[f] - b[f] == r["gain"] - r["loss"]
        assert r["delta_ppm"] == (a[f] - b[f]) * 2000
        assert r["lo_ppm"] <= r["hi_ppm"] and r["groups"] == 325
    for z in read("gate"):
        cap = z["cap"]
        a, b = f"emitted_{cap}", f"procedure_{cap}"
        pairs = [
            r
            for r in effects
            if r["policy"] == a and r["control"] == b and r["control_arm"] == "geometry"
        ]
        assert gate(by["program", a], by["geometry", b], pairs, cap) == z


def test_transitions_sum_to_marginals():
    by = index("scores")
    for (a, m), v in by.items():
        if m == "raw":
            continue
        parts = [r for r in read("transfer") if (r["arm"], r["policy"]) == (a, m)]
        assert sum(r["n"] for r in parts) == 500
        for f in ("fixed_t2", "clean", "complete"):
            assert (
                sum(r[f + "_before"] + r[f + "_gain"] - r[f + "_loss"] for r in parts)
                == v[f]
            )
    for v in read("limits"):
        assert v["lost_clean"] == sum(
            v[k] for k in ("accepted", "cut", "construction", "requests")
        )
        a, m = v["policy"].split("_", 1)
        assert (
            by[a, m + "_40"]["clean"] - by[a, m + "_10"]["clean"]
            == v["lost_clean"] - v["new_clean"]
        )


def test_structural_strata_reconcile():
    rows = read("strata")
    by = index("scores")
    for r in rows:
        if r["stratum"] == "all":
            z = by[r["arm"], r["policy"]]
            parts = [
                v
                for v in rows
                if v["stratum"] in ("both", "geometry_only", "program_only", "neither")
                and v["arm"] == r["arm"]
                and v["policy"] == r["policy"]
            ]
            for k in r.keys() - {"stratum", "arm", "policy"}:
                assert sum(p[k] for p in parts) == r[k]
                if k in z:
                    assert r[k] == z[k]
        assert r["exact_joint"] <= r["exact_clean"] <= min(r["clean"], r["exact"])
        assert r["strict"] <= r["fixed_t2"]


def test_conversion_is_conditional():
    by = index("scores")
    cs = index("conversion")
    assert len(cs) == 8
    for k, c in cs.items():
        assert c["verified"] == by[k]["clean"]
        assert c["joint"] == by[k]["joint"]
        assert c["retained_joint"] <= min(c["retained"], c["joint"])
        assert c["retained"] <= min(c["dxf"], c["mesh"]) <= c["verified"]
    for r in read("conversion_pairs"):
        assert (
            r["gain"] - r["loss"]
            == r["difference"]
            == cs["program", r["program"]][r["metric"]]
            - cs["geometry", r["geometry"]][r["metric"]]
        )


def test_pairs_chosen_by_first_topology():
    rows = [{"rank": i, "topology": v, "ok": i != 1} for i, v in enumerate("aabacd", 1)]
    assert pick(rows) == ([2, 3, 5], 5, 4)
    assert pick([]) == ([], 0, 0)


def test_reports_match_the_trajectories():
    count = read("eligibility")[0]["selected"]
    runs = read("assembly") + read("reference")
    proof = {(v["pair"], v["arm"], v["drawing"]): v for v in read("support")}
    assert len(runs) == 5 * count
    for r in runs:
        if r["ran"]:
            z = proof[r["pair"], r["arm"], r.get("drawing", "original")]
            assert r["frames"] == 240
            assert abs(z["start_mean_um"] - z["final_mean_um"] - r["drop_um"]) <= 1
            assert int(z["final_top_um"] < z["body_floor_um"]) == z["below"]

"""Check the evidence split between the development paper and the extended experiments."""

import re
from pathlib import Path

from tests.test_plan_evidence_tables import read

ROOT = Path(__file__).resolve().parents[1] / "paper"
ARTICLE = (ROOT / "manuscript.md").read_text(encoding="utf8")
MORE = (ROOT / "additional_experiments.md").read_text(encoding="utf8")


def test_supplement_files_and_cross_references():
    paths = {}
    for f in (
        "manuscript.md",
        "additional_experiments.md",
        "structural_diagnostics.md",
    ):
        text = (ROOT / f).read_text(encoding="utf8")
        paths[f] = text
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if link.startswith("https://"):
                continue
            name = link.partition("#")[0] or f
            assert (ROOT / name).is_file(), link
    for source, text in paths.items():
        for target, anchor in re.findall(r"\]\((\w+\.md)?#([^)]+)\)", text):
            f = target or source
            if f in paths:
                slugs = [
                    re.sub(r"[^\w -]", "", t.lower()).replace(" ", "-")
                    for t in re.findall(r"^#+ (.*)$", paths[f], flags=re.MULTILINE)
                ]
                assert anchor in slugs, (f, anchor)


def test_whole_design_tradeoff():
    rows = {
        r["event"]: r
        for r in read("paired_fidelity_events")
        if (r["method"], r["control"], r["metric"])
        == ("program_emitted", "geometry_raw", "t2")
    }
    assert sum(x["n"] for x in rows.values()) == 500
    r = rows["gain"]
    assert [r["n"], r["neither_down"], r["preserved_verified"]] == [37, 25, 18]
    assert "37 T2 gains over raw Geometry, 25 preserved" in ARTICLE
    assert "Eighteen of those also passed verification" in ARTICLE
    assert (
        rows["neither"]["n"] == 383
        and min(rows, key=lambda t: rows[t]["f1_delta"]) == "neither"
    )
    comp = {
        r["metric"]: r
        for r in read("paired8_lookup_pairs")
        if (r["support"], r["method"], r["control"])
        == ("all", "program_emitted", "geometry_procedure")
    }

    def number(v):
        return f"{v / 1e6:+.4f}".replace("-0.", "−.").replace("+0.", "+.")

    for key in ("iou_ppm", "f1_ppm"):
        a, b, c = [number(comp[key][k]) for k in ("ppm", "lo_ppm", "hi_ppm")]
        assert f"{a} [{b}, {c}]" in ARTICLE


def test_supplied_structure_counts_and_cross():
    cases = {r["reader"]: r for r in read("pairwalk_counts") if r["support"] == "all"}
    assert all(c["n"] == 1600 for c in cases.values())
    assert [cases[m]["roles"] for m in ("gap", "ends", "named")] == [618, 583, 680]
    assert [cases[m]["full"] for m in ("gap", "named")] == [357, 343]
    (row,) = [
        r
        for r in read("valuewalk_pairs")
        if r["support"] == "all" and r["method"] == "forward"
    ]
    assert (row["gain"], row["loss"]) == (4, 4)
    assert "618 designs" in MORE and "357 and 343 programs" in MORE
    assert "gained four and lost four" in MORE


def test_ease_interpretation_and_pairing():
    origins = {
        r["source"]: r["seams"] for r in read("ease_origins") if r["stage"] == "encoded"
    }
    assert (origins["all"], origins["explicit"]) == (1089, 1000)
    rows = {(r["scenario"], r["arm"]): r for r in read("ease_scenarios")}
    for arm, n in (("program_emitted", 69), ("geometry_procedure", 73)):
        assert rows["original", arm]["verified"] == 76
        assert rows["explicit", arm]["verified"] == n
    (pair,) = [
        r
        for r in read("ease_scenario_pairs")
        if (r["scenario"], r["control"], r["metric"])
        == ("explicit", "geometry_procedure", "verified")
    ]
    assert [pair[k] for k in ("gain", "loss", "mean_ppm", "lo_ppm", "hi_ppm")] == [
        11,
        15,
        -8000,
        -28000,
        12000,
    ]
    assert "11 gains and 15 losses (−0.8 points [−2.8, +1.2])" in ARTICLE


def test_cross_draft_supplement():
    def group(prefix):
        return {
            r["method"]: r for r in read(prefix + "_counts") if r["support"] == "all"
        }

    contacts = group("crosscontact")
    fields = group("crossfields")
    assert [contacts[m]["full"] for m in ("ordinal", "emission", "length")] == [
        110,
        105,
        25,
    ]
    assert [
        fields[m]["full"]
        for m in ("ordinal", "pooled_whole", "port_role", "rotated_role")
    ] == [110, 105, 106, 87]
    for m, k in (("ordinal", "ordinal"), ("emission", "pooled_whole")):
        assert all(
            contacts[m][a] == fields[k][a]
            for a in ("order", "kind", "direction", "full")
        )
    assert (contacts["ordinal"]["kind"], contacts["emission"]["kind"]) == (174, 191)
    pair = next(
        r
        for r in read("crossfields_pairs")
        if (r["support"], r["method"], r["baseline"], r["metric"])
        == ("all", "port_role", "ordinal", "full")
    )
    assert [pair[k] for k in ("groups", "gain", "loss", "lo_ppm", "hi_ppm")] == [
        325,
        3,
        7,
        -19531,
        2169,
    ]
    old = {r["support"]: r for r in read("materialvalues_counts")}
    choices = {
        (r["support"], r["metric"]): r
        for r in read("crosschoice_counts")
        if r["method"] == "port"
    }
    for r in read("twovalues_counts"):
        tag = r["support"]
        prev = old[tag]
        if tag != "gained":
            assert r["zero"] == choices[tag, "full"]["switch"]
            assert r["directed"] == choices[tag, "direction"]["switch"]
        assert r["adaptive"] + r["more"] == prev["direction"] == r["directed"]
        assert all(prev[k] == r[k] for k in ("n", "zero", "one", "two"))
        assert (
            r["two"] == sum(r["exact_" + k] for k in ("EE", "EG", "GG"))
            and r["multiple_pairs"] == 0
        )
        if tag == "all":
            assert [
                r[k]
                for k in (
                    "zero",
                    "one",
                    "two",
                    "more",
                    "exact_GG",
                    "fixed_EG",
                    "adaptive",
                )
            ] == [118, 28, 43, 12, 37, 150, 189]
            assert choices[tag, "full"]["either"] == 117
    assert "28 required one, 43 required two and 12 required at least three" in MORE


def test_learned_parameters_are_separate_from_assignment_bounds():
    def section(name, support="all"):
        return {
            r["method"]: r for r in read(name + "_counts") if r["support"] == support
        }

    shadow = section("slotlearntrain", "train")
    assert [shadow[m]["full"] for m in ("adaptive", "ordinal", "frequency")] == [
        507,
        498,
        515,
    ]
    pair = next(
        r
        for r in read("slotlearn_pairs")
        if (r["support"], r["baseline"], r["metric"]) == ("all", "select", "full")
    )
    assert [pair[k] for k in ("groups", "gain", "loss", "lo_ppm", "hi_ppm")] == [
        325,
        5,
        5,
        -11858,
        12712,
    ]
    for tag in ("all", "unseen", "novel"):
        model = section("slotlearn", tag)
        accept = section("slotaccept", tag)
        place = section("slotplace", tag)
        for k in ("adaptive", "select", "frequency"):
            assert model[k]["full"] == accept[k]["full"] == place[k]["full"]
        a = model["adaptive"]
        assert (
            a["full"]
            <= accept["best_group"]["full"]
            <= place["original"]["full"]
            == accept["best_stitch"]["full"]
        )
        assert (
            a["role_fixed"]
            == place["both"]["full"]
            == accept["reassign"]["full"]
            <= a["supply"]
            <= a["capacity"]
        )
        assert (
            a["slots"] == accept["group"]["tested"]
            and a["assigned"] == accept["stitch"]["tested"]
        )
        if tag != "all":
            assert a["full"] == a["role_fixed"] == (3 if tag == "unseen" else 0)
    a = section("slotlearn")["adaptive"]
    assert [a[k] for k in ("full", "role_fixed", "supply", "capacity", "shared")] == [
        115,
        126,
        129,
        189,
        308,
    ]
    p = section("slotplace")
    assert [
        p[k]["full"]
        for k in ("original", "alternates", "relocate", "both", "local", "context")
    ] == [119, 121, 125, 126, 114, 112]
    combos = [r for r in read("slotplace_combos") if r["support"] == "all"]
    assert {(r["alternate"], r["relocate"]): r["n"] for r in combos} == {
        (0, 0): 0,
        (0, 1): 5,
        (1, 0): 1,
        (1, 1): 1,
    }
    assert (
        p["context"]["moved_designs"] == 169 and sum(r["context"] for r in combos) == 0
    )
    assert all(
        read(k + "_gate")[0]["draw"] == 0
        for k in ("slotlearn", "slotaccept", "slotplace")
    )
    assert (
        "from 110 to 115 compared with Ordinal" in MORE
        and "169 designs but recovered none" in MORE
    )

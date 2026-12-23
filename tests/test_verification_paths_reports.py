"""Cross-check four-way data, the two follow-ups and the paper."""

from pathlib import Path

from tests.test_boundary_beam_reports import read


def test_unions():
    rows = read("verification_paths")
    assert len(rows) == 96
    totals = read("verification_union")
    assert len(totals) == 6
    for t in totals:
        group = [
            r for r in rows if (r["subset"], r["metric"]) == (t["subset"], t["metric"])
        ]
        assert len(group) == len({r["path"] for r in group}) == 16
        for r in group:
            assert sum(
                int(r[k]) for k in ("geometry", "program", "both", "neither")
            ) == int(r["n"])
        assert sum(int(r["n"]) for r in group) == int(t["n"])
        for name in ("G", "C", "P", "E", "GP", "CE", "GC", "PE", "GE", "GCPE"):
            assert sum(
                int(r["n"])
                for r in group
                if any(r["path"][1 + "GCPE".index(k)] == "1" for k in name)
            ) == int(t[name])
        z = {r["path"]: r["n"] for r in group}
        assert z["v0101"] == t["both_gain"]
        assert z["v1010"] == t["both_loss"]


def test_overlapping_diagnostics():
    d = read("verification_discord")
    a = read("discordant_assignment")
    c = read("discordant_contacts")
    assert (len(d), len(a), len(c)) == (16, 28, 48)
    for side, winner, all_n, one_sided in (
        ("geometry", "E", 359, 13),
        ("program", "G", 374, 28),
    ):
        counts = {
            r["reason"]: int(r["n"])
            for r in d
            if r["subset"] == "all" and r["winner"] == winner
        }
        assert sum(counts.values()) == 15
        for k, n in (
            ("all", all_n),
            ("other_complete", one_sided),
            ("other_wins", counts["incomplete"]),
        ):
            assert (
                sum(int(r["n"]) for r in c if r["drawing"] == side and r["subset"] == k)
                == n
            )
            if k != "all":
                assert (
                    sum(
                        int(r["n"])
                        for r in a
                        if r["drawing"] == side and r["subset"] == k
                    )
                    == n
                )
    assert (
        sum(int(r["n"]) for r in d if r["subset"] == "all" and r["reason"] == "reader")
        == 6
    )
    b = [r for r in a if r["subset"] == "other_wins"]
    assert sum(int(r["oriented"]) for r in b) == 12
    assert sum(int(r["exact"]) for r in b) == 1
    assert sum(int(r["n"]) for r in b if r["reason"] == "tied") == 1
    assert sum(int(r["n"]) for r in b if r["reason"] in ("edge", "panel")) == 11
    assert not any(int(r["n"]) for r in a if r["reason"] == "limited")
    article = (
        Path(__file__).resolve().parents[1] / "paper" / "manuscript.md"
    ).read_text(encoding="utf8")
    for phrase in (
        "recovered six losing drawings",
        "remaining 17 lacked",
        "12 already reproduced",
        "other 11 required",
    ):
        assert phrase in article

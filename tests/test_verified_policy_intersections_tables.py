import csv
from pathlib import Path


def records(name):
    with (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports", name + ".csv")
        .open(encoding="utf8") as f
    ):
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_identity_and_family():
    cells = records("policy_intersections")
    guide = {r["support"]: r for r in records("policy_survival")}
    assert len(cells) == 12 and sum(t["n"] for t in cells) == 500
    for r in records("reader_profiles"):
        if r["metric"] == "verified":
            assert r["n"] == sum(
                t["n"]
                for t in cells
                if all(
                    t[k] == r[k] for k in ("equal", "length", "procedure", "emitted")
                )
            )
    for r in records("exempt_scores"):
        assert guide["all"][r["method"]] == r["verified"]
    controls = ("raw", "equal", "length", "procedure", "ratio", "lookup_mask", "mask")
    for t in cells:
        assert (
            bool(
                t["emitted"] and not any(t[x] for x in ("equal", "length", "procedure"))
            )
            == bool(t["emitted"] and not t["mask"])
            == bool(t["emitted"] and not any(t[x] for x in controls))
        )
        if t["emitted"] and not t["mask"]:
            assert t["add_ease"] + t["add_gather"] == 1
        assert not t["emitted"] or t["mask"] or t["add_ease"] or t["add_gather"]
    assert (
        sum(t["n"] for t in cells if any(t[x] for x in controls) and not t["emitted"])
        == guide["reverse"]["n"]
        == 4
    )
    for name in ("four", "mask_gain", "survive"):
        assert [
            guide[name][k] for k in ("n", "add_ease", "add_gather", "contours", "sewn")
        ] == [5, 4, 1, 3, 3]
    assert guide["full_only"]["n"] == 0


def test_manuscripts_distinguish_length_and_declarations():
    cells = records("policy_intersections")
    wins = [r for r in cells if r["emitted"] and not r["length"]]
    assert sum(r["n"] for r in wins) == 15
    assert sum(r["n"] for r in wins if r["equal"] and r["procedure"]) == 10
    assert sum(r["n"] for r in cells if r["length"] and not r["emitted"]) == 1
    for name in ("brief", "manuscript"):
        text = (
            Path(__file__).resolve().parents[1] / "paper" / (name + ".md")
        ).read_text(encoding="utf8")
        assert "Emitted gained 15 and lost one" in text
        assert "three contour groups" in text
        assert "verified-policy-intersections-results.md" in text

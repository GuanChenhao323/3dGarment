"""Check published S79/S80 accounting, including the reused control and decisions."""

import csv
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def read(name):
    with (REPORTS / (name + ".csv")).open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


def test_published_panel_support_and_pairing():
    prior = {}
    for name in ("boundary_beam", "beam_bundle"):
        rows = read(name)
        cells = {(r["subset"], r["method"]): r for r in rows}
        assert len(rows) == len(cells) == 9
        for (tag, m), r in cells.items():
            assert int(r["n"]) == {"all": 500, "unseen": 111, "novel": 42}[tag]
            assert (
                int(r["kept"]) + int(r["pruned"])
                == int(r["initial"])
                <= int(r["budget"])
            )
            assert r["unknown"] == r["empty"] == r["cap"] == "0"
            assert (
                int(r["four_exact"])
                <= int(r["support"])
                <= int(r["local"])
                <= int(r["n"])
            )
            for p in ("first_", "four_"):
                assert (
                    int(r[p + "amount"])
                    <= int(r[p + "direction"])
                    <= int(r[p + "exact"])
                    <= int(r[p + "graph"])
                )
            if m == "balanced":
                assert prior.setdefault(tag, r) == r
        pairs = read(name + "_pairs")
        assert (
            len({(r["subset"], r["method"], r["control"], r["metric"]) for r in pairs})
            == len(pairs)
            == 81
        )
        for r in pairs:
            a, b = [cells[r["subset"], r[m]] for m in ("method", "control")]
            assert a["budget"] == b["budget"]
            k = r["metric"]
            assert int(a[k]) - int(b[k]) == int(r["gain"]) - int(r["loss"])
            if name == "beam_bundle" and k.startswith("first_"):
                assert r["gain"] == r["loss"] == "0"
        assert read(name + "_gate") == [{"advance": "0"}]
    assert prior["novel"]["support"] == "8"
    assert prior["all"]["support"] == "319"

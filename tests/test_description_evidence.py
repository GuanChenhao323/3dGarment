"""Check identities across independently graded public development tables."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def tab(name, *columns):
    with (ROOT / (name + ".csv")).open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    t = {
        tuple(r[k] for k in columns): {
            k: int(v) for k, v in r.items() if k not in columns
        }
        for r in rows
    }
    assert len(t) == len(rows)
    return t


def test_disjoint_support_and_shared_baselines():
    tables = [
        tab(s + "_scores", "support", "method") for s in ("silent", "blocks", "menus")
    ]
    for t in tables:
        for arm in {m for _, m in t}:
            for suffix in ("", "_text"):
                x = t["all" + suffix, arm]
                assert x["n"] == (337 if suffix else 500)
                for k, v in x.items():
                    assert v == sum(
                        t[group + suffix, arm][k]
                        for group in ("familiar", "boundary", "novel")
                    )
    for key, row in tables[0].items():
        if key[1] in ("joint", "caption"):
            for t in tables[1:]:
                assert all(row[k] == v for k, v in t[key].items())


def test_description_difference_and_exchange_proof():
    cap = tab("silent_scores", "support", "method")
    changes = tab("silent_changes", "support", "method", "control", "metric")
    blocks = tab("blocks_flow", "support")
    access = tab("menus_access", "support")
    scores = tab("menus_scores", "support", "method")
    for (tag,), b in blocks.items():
        x = access[tag,]
        v = changes[tag, "caption", "silent", "incidence"]
        assert (
            v["gain"] - v["loss"]
            == cap[tag, "caption"]["incidence"] - cap[tag, "silent"]["incidence"]
        )
        assert (
            b["n"] - b["both"] - b["joint_only"] - b["caption_only"] == x["parent_miss"]
        )
        assert b["unknown"] == x["limit"] == 0
        assert b["extra"] == x["recoverable"] >= x["restricted_new"]
        assert x["necessary"] <= x["open_new"] <= x["parent_miss"]
        assert x["necessary"] <= x["outside_hits"]
        assert x["necessary"] <= x["gained"] <= x["changed"]
        assert (
            x["gained"] - x["lost"]
            == scores[tag, "open"]["incidence"] - scores[tag, "restricted"]["incidence"]
        )
        assert x["open_new"] - x["necessary"] <= x["recoverable"]
        assert (
            scores[tag, "open"]["valid"]
            == scores[tag, "restricted"]["valid"]
            == scores[tag, "silentopen"]["valid"]
            == b["n"]
        )

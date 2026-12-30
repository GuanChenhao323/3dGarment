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


def test_paired_contact_votes():
    rows = records("contact_votes_scores")
    table = {(r["group"], r["arm"]): r for r in rows}
    assert len(table) == len(rows) == 18
    for r in records("image_center_scores"):
        if r["arm"] == "joint":
            assert all(table[r["group"], "joint"][k] == v for k, v in r.items())
    for r in rows:
        assert (
            r["n"] - r["failed"]
            >= r["panels"]
            >= r["external_count"]
            >= r["external"]
            >= r["self_contacts"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
            >= r["exact_full"]
        )
        assert (
            r["oriented"]
            >= r["available_shared"]
            >= r["selected_shared"]
            >= r["full"]
            >= r["exact_full"]
        )
        assert r["oriented"] >= r["kind"] >= r["donor"] >= r["selected_shared"]
    pairs = records("contact_votes_pairs")
    assert len({(r["group"], r["metric"], r["control"]) for r in pairs}) == 132
    for r in pairs:
        g, m = r["group"], r["metric"]
        n = table[g, "joint"]["n"]
        assert r["control"] in ("joint", "pair")
        diff = table[g, "triple"][m] - table[g, r["control"]][m]
        assert r["higher"] - r["lower"] == diff
        assert abs(diff * 1e6 / n - r["delta"]) <= 1
        assert 0 <= r["higher"] + r["lower"] <= n
        assert r["lo"] <= r["hi"]
    a, b = "joint", "triple"
    gate = {
        "over_pair": int(
            table["novel", b]["incidence"] > table["novel", "pair"]["incidence"]
        ),
        "novel": int(
            table["novel", b]["incidence"] - table["novel", a]["incidence"] >= 3
        ),
        "signed": int(
            table["novel", b]["oriented"] - table["novel", a]["oriented"] >= 1
        ),
        "external": int(
            table["external_new", b]["incidence"]
            >= table["external_new", a]["incidence"]
        ),
        "retain": int(
            min(table["all", b][m] - table["all", a][m] for m in ("oriented", "full"))
            >= -5
        ),
        "valid": int(not table["all", b]["failed"]),
    }
    assert records("contact_votes_gate") == [{**gate, "draw": int(all(gate.values()))}]


def test_count_paths():
    scores = {(v["group"], v["arm"]): v for v in records("contact_votes_scores")}
    choices = {(v["group"], v["arm"]): v for v in records("contact_votes_choices")}
    changes = {v["group"]: v for v in records("contact_votes_changes")}
    paths = {(v["group"], v["arm"]): v for v in records("contact_vote_paths")}
    assert len(choices) == len(paths) == 12 and len(changes) == 6
    for (g, k), r in choices.items():
        n = r["n"]
        a, b = scores[g, "joint"], scores[g, k]
        p = paths[g, k]
        assert p["n"] == a["n"] == b["n"] == n
        count = "right_two" if k == "pair" else "right_three"
        assert (
            p["initial_correct"] == a[count]
            and p["initial_hidden"] == a[count] - a["incidence"]
        )
        assert p["final"] == b[count] == r[count]
        assert p["mode"] == r["mode_hit"] <= p["neighbor"] <= p["seen"] <= n
        assert p["top"] == r["keep"]
        assert p["fixed"] - p["broken"] == b[count] - a[count]
        assert p["gain"] - p["loss"] == b["incidence"] - a["incidence"]
        assert p["gain"] == p["gain_from_correct"] + p["recovered"]
        assert p["fixed"] == p["wrong_graph"] + p["recovered"]
        assert (
            sum(
                p[t]
                for t in (
                    "initial_correct",
                    "outside",
                    "distant",
                    "outvoted",
                    "tied",
                    "failed",
                    "declined",
                    "wrong_graph",
                    "recovered",
                )
            )
            == n
        )
        assert p["failed"] <= r["node_limit"] + r["infeasible"]
        assert (
            r["accept"] + r["decline"] + r["keep"] + r["infeasible"] + r["node_limit"]
            == n
        )
        assert p["broken"] + p["fixed"] <= r["accept"]
        if k == "triple":
            assert p["seen"] == b["seen_three"]
            z = changes[g]
            for field in (
                "mode_two",
                "right_two",
                "right_three",
                "incidence",
                "oriented",
                "full",
            ):
                t = choices if field == "mode_two" else scores
                assert (
                    z["gain_" + field] - z["loss_" + field]
                    == t[g, "triple"][field] - t[g, "pair"][field]
                )

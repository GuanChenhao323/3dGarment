import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="utf8"
    ) as f:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


def group(name, tag="all"):
    return {r["method"]: r for r in read(name) if r["support"] == tag}


def test_assignment_and_transfers():
    for tag in ("all", "complete", "correct", "treated"):
        rows = group("anchor_scores", tag)
        effects = [r for r in read("anchor_effects") if r["support"] == tag]
        assert len(effects) == 7
        for r in rows.values():
            assert r["final_bad"] == r["initial_bad"] + r["harmed"] - r["repaired"]
            assert (
                r["final_pass"] == rows["no_ease"]["final_pass"] + r["gain"] - r["loss"]
            )
            assert r["matched"] == sum(t["matched"] for t in effects)
        for field, prefix in (("initial_bad", "pre_"), ("final_bad", "")):
            assert rows["early"][field] - rows["no_ease"][field] == sum(
                t[prefix + "loss"] - t[prefix + "gain"] for t in effects
            )
        m = next(v for v in read("anchor_mechanism") if v["support"] == tag)
        assert m["loss"] == sum(v["loss"] for v in effects) == m["direct_wrong"]
        assert (
            rows["early"]["matched"]
            + sum(v for k, v in m.items() if k.startswith("unmatched_"))
            == group("supported_scores", tag)["early"]["predicted"]
        )


def test_excess_decomposition():
    data = read("excess_totals")
    for a in read("excess_pairs"):
        rows = [r for r in data if r["stage"] == a["stage"]]
        k = a["metric"] + "_nm"

        def get(method, k=k, rows=rows, stage=a["stage"]):
            v = {r["support"]: r for r in rows if r["method"] == method}
            for field in ("matched", "target_nm", k):
                assert v["all"][field] == sum(
                    v[t][field]
                    for t in (
                        "equal",
                        "gather",
                        "amount",
                        "opposite",
                        "correct",
                        "shared",
                        "disjoint",
                    )
                )
            if stage == "post" and k != "mean_nm":
                assert v["all"][k] == group("supported_scores")[method][k]
            return v["all"][k]

        assert a["delta_nm"] == round((get("early") - get("no_ease")) / 500)


def test_equal_budget_effects():
    v = group("supported_scores")
    for r in v.values():
        assert r["n"] == 500 and r["matched"] == 10138 and r["predicted"] == 13992
        assert r["bad"] == v["early"]["bad"] + r["loss_early"] - r["gain_early"]
        assert r["bad"] == v["no_ease"]["bad"] + r["loss_base"] - r["gain_base"]
    for r in read("supported_pairs"):
        k = r["metric"]
        scale = 1 if r["unit"] == "nm" else 1000000
        assert r["delta"] == round(
            scale * (v["supported"][k] - v[r["control"]][k]) / 500
        )
        assert r["groups"] == 325 and r["lower"] + r["higher"] <= 500
    for r in read("supported_fractions"):
        assert r["zero"] + r["full"] + r["partial"] == r["n"]
    assert (
        v["uniform"]["different"]
        == group("supported_scores", "different")["uniform"]["n"]
        == 72
    )
    assert read("supported_gate")[0]["location"] == 1

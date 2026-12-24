from experiments.structure.projected_fallback import audit, tables


def test_source_partition():
    def verdict(ok, reason):
        fields = audit.summarize(
            reason == "matched", reason == "fallback", False, False
        )
        return {
            **fields,
            "t2": ok,
            "strict": ok,
            "matched_bad": fields["matched"],
            "fallback_bad": fields["fallback"],
            "gather_overlap": 0,
            "any_overlap": 0,
            "sensitivity": ok + fields["fallback_only"],
        }

    def pair(a, b):
        return {"same": 1, "predicted": a, "equal": b}

    p = verdict(1, None)
    e = verdict(0, "matched")
    f = verdict(0, "fallback")
    r = tables(
        [pair(p, p)] * 148 + [pair(p, e)] * 33 + [pair(f, p)] * 81 + [pair(e, e)] * 238
    )
    assert r["projected_fallback_pairs.csv"][2]["net"] == 33
    assert r["projected_fallback_causes.csv"][0]["fallback_only"] == 81

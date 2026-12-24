from experiments.structure.projected_match_cross import classify, summarize


def test_relation_changes():
    flat = ["seam_equal", ["a", 0], ["b", 0]]
    gather = ["gather", *flat[1:], 1.6]
    ease = ["ease", *flat[1:], 0.03]
    assert classify(flat, gather) == "omitted"
    assert classify(gather, flat) == "extra_plain"
    assert classify(gather, ease) == "extra_ease"
    assert classify(flat, ease) == "ease_flat"
    assert classify(gather, ["gather", flat[2], flat[1], 1.6]) == "reversed"
    assert classify(gather, [*gather[:3], 1.9]) == "amount"
    assert classify(gather, gather) == "agree"


def test_mixed_needs():
    a = {"kind": "omitted", "changed": 1, "needs": 1, "self_ok": 1, "unmatched": 1}
    b = {**a, "needs": 0, "unmatched": 0}
    seq = [{"failed": "predicted", "seams": x} for x in ([], [a, b], [a], [b])]
    counts, seams = summarize(seq, "all", "predicted")
    assert counts["losses"] == 4 and counts["affected"] == counts["all_self"] == 3
    assert counts["none"] == counts["some"] == counts["all"] == 1
    assert seams[0]["n"] == 4 and seams[0]["needs_unmatched"] == 2

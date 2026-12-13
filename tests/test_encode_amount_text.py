from encode_amount_text import encode, match, terms


def test_only_unique_exact_paths_outside_official_test():
    r = {"design_id": "c", "garment_id": "a__b__c"}
    assert match(r, {"c": [("train", "a/b/c")]}) == "eligible"
    assert match(r, {"c": [("train", "a/b/c")] * 2}) == "ambiguous"
    assert match(r, {"c": [("test", "a/b/c")]}) == "excluded"
    assert match(r, {"c": [("validation", "q/b/c")]}) == "mismatch"


def test_no_id_or_numeric_token_and_no_validation_fitting():
    assert terms("blue pleats at 10cm") == {
        "blue",
        "pleats",
        "at",
        "blue pleats",
        "pleats at",
    }
    x, a = encode([{"w"}] * 6 + [{"t"}] * 6 + [{"s"}] * 10, 12)
    _, b = encode([{"w"}] * 6 + [{"t"}] * 6, 12)
    assert a == b and not x[12:].any()

from harvest_roundtrip import ARMS, statistics


def test_no_cancellation_at_tolerance():
    def seam(a, b):
        return {
            "kind": "gather",
            "flags": [],
            "errors": dict(zip(ARMS, [a, a, b, b], strict=True)),
        }

    row = {
        "seams": [seam(3.0, 3.01), seam(4.0, 2.99), seam(3.01, 4.0)],
        "original": {},
        "stored": {"spike": 2},
        "stratum": "novel",
        "witness": {"radius": 15.0, "cut": {}},
    }
    t = statistics([row])
    s = t["roundtripref_seams.csv"][0]
    assert s["persistent"] == s["introduced"] == s["removed"] == 1
    assert s["harvest"] == s["decoded"] == 2
    c = t["roundtripref_cases.csv"][0]
    assert c["new_cut"] == c["within30"] == 1 and c["within10"] == 0

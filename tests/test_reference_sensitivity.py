from reference_sensitivity import provenance, tags


def test_interface_warning_is_not_uncertain_intent():
    a = {
        "seams": [
            {
                "flags": ["program_warning"],
                "errors": {
                    "harvest": 3.0,
                    "ratio": 3.01,
                    "geometry": 2.0,
                    "decoded": 2.0,
                },
            }
        ],
        "stored": {},
    }
    assert tags(a) == ("unflagged", "warning", "within", "clean")
    a["seams"][0]["flags"].append("intent_uncertain")
    assert tags(a) == ("flagged", "warning", "within", "clean")
    p = provenance([a])
    assert p[0]["ratio_changes_raw"] == 1 and p[2]["n"] == 0

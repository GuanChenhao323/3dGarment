import json

import pytest
from grade_contact_swap import consistency


def test_checks_mutations_to_retained_panels_contacts_and_requests():
    host = {
        "panels": [{"name": k, "edges": [1, 2, 3]} for k in "ABC"],
        "stitches": [[["A", 0], ["B", 0], 1], [["A", 1], ["C", 0], 0]],
        "relations": [0, 0],
    }
    g = json.loads(json.dumps(host))
    g["stitches"][1][0][1] = 2
    r = {"text": json.dumps(g), "old": ["C"], "new": ["C"], "kept": [0], "changes": 2}
    consistency(host, r, "program")
    with pytest.raises(ValueError):
        consistency(host, {**r, "changes": 0}, "program")
    g["relations"][0] = ["gather", 1, 1.1]
    with pytest.raises(ValueError):
        consistency(host, {**r, "text": json.dumps(g)}, "program")
    g["panels"][1]["edges"].append(0)
    with pytest.raises(ValueError):
        consistency(host, {**r, "text": json.dumps(g)}, "geometry")

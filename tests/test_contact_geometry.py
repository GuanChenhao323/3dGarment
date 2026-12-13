from draw_contact_continuations import MODES, SOURCES, candidates
from grade_contact_geometry import grade, tables


def test_missing_design_is_retained():
    v = {
        "baseline": [],
        "paths": {},
        "menu": {m: [] for m in SOURCES[1:]},
        "selected": {
            m: dict.fromkeys(("mean", "priority", "overlap"), None) for m in SOURCES[1:]
        },
    }
    assert candidates(v) == dict.fromkeys(SOURCES, None)
    scores, _ = grade({"status": "empty"}, None, None, None, 0)
    assert all(scores[k]["generation_rejected"] for k in MODES)
    t = tables([{"scores": dict.fromkeys(SOURCES, scores)}])
    assert len(t["scores.csv"]) == 12
    assert all(r["n"] == r["generation_rejected"] == 1 for r in t["scores.csv"])
    assert all(r["tied"] == 1 for r in t["moves.csv"])

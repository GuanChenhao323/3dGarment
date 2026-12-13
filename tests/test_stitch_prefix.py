import pytest
from stitch_prefix import Prefix

from sewable.gen.stitch_program import compact


def sample():
    return {
        "meta": {"units": "mm", "n_panels": 2, "n_stitches": 2, "compact_mirror": 0},
        "panels": [
            {
                "name": name,
                "verts": [[0, 0], [1, -4], [12, 23]],
                "edges": [["line"], ["quad", [0, -4]], ["cubic", [0, 0], [1, 1]]],
                "place": [0, 0, 0, -10, 5, 0],
            }
            for name in ("f", "front")
        ],
        "stitches": [[["f", 0], ["front", 2], 0], [["f", 1], ["front", 0], 1]],
        "relations": [0, ["gather", 1, 1.2]],
    }


@pytest.mark.parametrize("arm", ["geometry", "program"])
def test_chunk_boundaries(arm):
    r = sample()
    if arm == "geometry":
        del r["relations"]
    text = compact(r)
    for step in [1, 2, 3, 11, len(text)]:
        state = Prefix(arm)
        for start in range(0, len(text), step):
            prev = state
            state = state.trial(text[start : start + step])
            assert state is not None and not prev.done
        assert state.done and state.trial("x") is None
        assert state.joins == 2 and len(state.live) == 2
        assert state.rules == (2 if arm == "program" else 0)


def test_dynamic_rules():
    bad = sample()
    for field in ["n_panels", "n_stitches"]:
        bad["meta"][field] = 1
        assert Prefix("program").trial(compact(bad)) is None
        bad = sample()
    for ref in [["f", 0], ["bad", 2], ["f", 3], ["front", 2]]:
        bad["stitches"][1][1] = ref
        assert Prefix("program").trial(compact(bad)) is None
    for rules in [[0], [0, 0, 0], [["gather", 0, 1.01], 0], [0, ["ease", 1, 0.7]]]:
        bad = sample()
        bad["relations"] = rules
        assert Prefix("program").trial(compact(bad)) is None
    bad = sample()
    bad["panels"][0]["edges"].pop()
    assert Prefix("program").trial(compact(bad)) is None
    assert Prefix("geometry").trial(compact(sample())) is None

import pytest
from continue_generated_geometry import CAP, check, prefix, sha, start

from sewable.gen.stitch_program import compact
from tests.test_stitch_prefix import sample


def test_rejected_and_invalid():
    check("", {"status": "generation_rejected", "source": sha("")})
    with pytest.raises(ValueError):
        prefix(compact(sample()))
    with pytest.raises(ValueError):
        prefix("{")


def test_forced_drawing_immutable():
    obj = sample()
    del obj["relations"]
    text = compact(obj)
    t = prefix(text)
    assert t.endswith(',"relations')
    for codes in ([0, 0], [["gather", 0, 1.23], 0], [["ease", 1, 0.05], 0]):
        suffix = '":' + compact(codes) + "}"
        state = start(t)
        assert state.feed(suffix) and state.done and state.rules == 2
        r = {
            "prefix": sha(t),
            "prefix_tokens": 150,
            "source": sha(text),
            "suffix": suffix,
            "status": "complete",
            "diagnostics": {
                "complete": True,
                "tokens": 12,
                "phase": "done",
                "dead_end": False,
            },
        }
        check(text, r)
        with pytest.raises(ValueError):
            check(text, {**r, "suffix": suffix + "x"})
        with pytest.raises(ValueError):
            check(text, {**r, "prefix_tokens": CAP - 1})
        with pytest.raises(ValueError):
            check(text.replace("front", "z"), r)
    check(
        text,
        {
            "prefix": sha(t),
            "prefix_tokens": CAP,
            "source": sha(text),
            "status": "prefix_limit",
        },
    )

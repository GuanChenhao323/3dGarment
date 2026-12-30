import pytest

from experiments.structure import joint_initial_cut as testbed


def inputs(same=False):
    def entry(bad):
        return {
            "drawing": {"status": "ok", "geometry": {"stitches": [[1, 2]], "bad": bad}},
            "rules": {"a": [7]},
        }

    row = {
        "input": {testbed.RAW: "source"},
        "same": int(same),
        "entries": {"a": entry(True)},
    }
    if not same:
        row["entries"]["m"] = entry(False)
    free = entry(False)
    free["rules"] = {"aligned": [7]}
    return [row, free]


def test_blind_choices_without_solutions_or_targets(monkeypatch):
    monkeypatch.setattr(testbed, "compact", lambda x: x)
    monkeypatch.setattr(testbed, "parse_output", lambda obj, _: [obj])
    monkeypatch.setattr(testbed, "failures", lambda p: p["bad"])
    sig = {testbed.RAW: "source"}
    assert testbed.choose(1, inputs(), sig)["selected"] == {"ga": "free", "gm": "ma"}
    assert testbed.choose(1, inputs(True), sig)["selected"] == {
        "ga": "free",
        "gm": "free",
    }
    x = inputs()
    x[0]["entries"]["a"]["drawing"] = {"status": "rejected"}
    assert testbed.choose(1, x, sig)["selected"] == {"ga": "aa", "gm": "ma"}


def test_changed_commands_or_partners_are_rejected():
    for k in ("commands", "partners"):
        x = inputs()
        if k == "commands":
            x[1]["rules"]["aligned"][0] = 3
        else:
            x[1]["drawing"]["geometry"]["stitches"] = []
        with pytest.raises(ValueError, match="Changed commands"):
            testbed.choose(1, x, {testbed.RAW: "source"})
    with pytest.raises(ValueError, match="Different Free"):
        testbed.choose(1, inputs(), {testbed.RAW: "other"})


def test_illegal_post_projection_switch():
    sig = dict.fromkeys(testbed.PRED, "same")
    row = {
        "input": sig,
        "scores": {
            k: {"raw": {"valid": 1, "t1_fail": 0}, "final": {"t1_fail": 1}}
            for k in ("aa", "ma", "free")
        },
    }
    choice = {"input": sig, "selected": {"ga": "free", "gm": "ma"}}
    with pytest.raises(ValueError, match="Unexpected fallback"):
        testbed.grade(1, [choice, row], {})

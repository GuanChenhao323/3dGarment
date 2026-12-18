from propose_stitch_edits import propose

A = (("a", 0), ("b", 0))
B = (("a", 1), ("b", 1))
C = (("a", 2), ("b", 2))


def host():
    return {
        "links": {A, B, C},
        "sizes": {"a": 3, "b": 3},
        "named": {A, B},
        "sized": {A, B, C},
        "blocked": {B, C},
        "emitted": {A},
    }


def test_only_a_joint_veto_deletes_a_stitch():
    v = propose(host(), None, "program")
    assert v["transfer"] == 0
    assert v["proposals"] == {
        "veto": [A, C],
        "named": [C],
        "interval": [A],
        "sized": [A],
        "emitted": [B, C],
        "peer": [A, B, C],
        "intersection": [A, B, C],
    }


def test_peer_supplies_whole_set_only_for_compatible_panels():
    x = host()
    y = {"links": {A}, "sizes": {"a": 3, "b": 4}}
    assert propose(x, y, "geometry")["proposals"]["peer"] == [A, B, C]
    y["sizes"]["b"] = 3
    x["links"] = {C}
    r = propose(x, y, "geometry")
    assert (
        r["transfer"]
        and r["proposals"]["peer"] == [A]
        and r["proposals"]["intersection"] == []
    )
    assert "emitted" not in r["proposals"]

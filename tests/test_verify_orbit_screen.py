import pytest
from verify_orbit_screen import ARMS, GATES, decide


def eligible():
    scores = [
        {k: dict.fromkeys((m for m, _, _ in GATES), 0) for k in ARMS}
        for _ in range(500)
    ]
    scores[0]["adaptive"].update(complete=1, verified=1)
    return scores


@pytest.mark.parametrize("metric,base,minimum", GATES)
def test_individual_veto(metric, base, minimum):
    scores = eligible()
    assert all(g["passed"] for g in decide(scores))
    if metric == "t1_fail":
        scores[1]["adaptive"][metric] = 1
    else:
        scores[1][base][metric] = 1
    veto = [g for g in decide(scores) if not g["passed"]]
    assert len(veto) == 1
    assert (veto[0]["metric"], veto[0]["control"], veto[0]["oriented_diff"]) == (
        metric,
        base,
        minimum - 1,
    )


def test_incomplete_screen():
    with pytest.raises(ValueError):
        decide(eligible()[1:])


def test_pilot_precedes_full_drawing():
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as temp:
        _check_stamps(Path(temp))


def _check_stamps(tmp_path):
    from grade_orbit_margin import SOURCES, source_part, source_stamps

    for k in SOURCES:
        part = "first" if k == "orbit_draw" else "all"
        assert source_part(k, True) == part and source_part(k, False) == "all"
        src = tmp_path / k / part
        src.mkdir(parents=True)
        (src / "done.json").write_text(k)
    stamps = source_stamps(tmp_path)
    folder = tmp_path / "orbit_draw/all"
    folder.mkdir()
    (folder / "done.json").write_text("new phase")
    assert stamps == source_stamps(tmp_path)
    (tmp_path / "orbit_draw/first/done.json").write_text("changed")
    assert stamps != source_stamps(tmp_path)

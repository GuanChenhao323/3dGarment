from experiments.structure.detail_errors import ARMS, advance
from tests.test_boundary_beam_reports import read


def test_published_detail_results():
    (c,) = read("detail_coverage")
    c = {k: int(v) for k, v in c.items()}
    assert (
        0
        < c["fully_covered"]
        <= c["eligible_designs"]
        <= c["gather_designs"]
        <= c["held"]
    )
    assert c["eligible_designs"] <= c["eligible_requests"] <= c["requests"]
    data = {r["method"]: r for r in read("detail_errors")}
    assert tuple(data) == ARMS
    errors = {k: float(r["log_mae"]) for k, r in data.items()}
    total = {k: int(r["complete"]) for k, r in data.items()}
    assert c["advance"] == advance(errors, total) == 0
    for k, r in data.items():
        assert int(r["gains"]) - int(r["losses"]) == total[k] - total["base"]
        assert int(r["full_complete"]) <= min(c["fully_covered"], total[k])
        assert total[k] <= int(r["hits"]) <= c["eligible_requests"]
        assert abs(errors[k] - errors["base"] - float(r["error_change"])) < 2e-9
        assert (
            abs(
                (total[k] - total["base"]) * 100 / c["eligible_designs"]
                - float(r["change_pp"])
            )
            < 1e-6
        )

from experiments.structure import grade_port_peak as c


def test_gate_requires_fidelity_coverage_and_verified_retention():
    def point(k, f=800000000, t=102, h=68, v=76):
        return {
            "policy": k,
            "f1_ppm": f,
            "iou_ppm": 800000000,
            "t2": t,
            "joint": h,
            "verified": v,
            "n": 500,
        }

    def choose(**kw):
        main = {
            "raw": point("raw", 801000000, 11),
            "always_program": point("always", t=112),
            "uniform_program": point("uniform"),
            "reserve_program": point("reserve", **kw),
        }
        return [q["chosen"] for q in c.gate(main)]

    assert choose() == [0, 1]
    assert choose(f=799999999) == [1, 0]
    for fail in ({"t": 101}, {"h": 67}, {"v": 75}):
        assert choose(f=800000001, **fail) == [1, 0]

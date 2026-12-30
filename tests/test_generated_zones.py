"""Safety conditions for the generated transfer study."""

from experiments.assembly.generated_zones import qualifies, tables


def candidate(gap=0.0, whole=0, collision=1):
    def run(hit, moved, value, freeze):
        return {
            "steps": [{"after": hit, "moved": moved, "whole": freeze}],
            "frames": [
                {"gap": value, "peak": 4.0, "strain": 0.1, "depth": 0.6, "n": hit}
            ],
        }

    return {
        "initial": 0,
        "original": run(collision, 0, 0.0, 0),
        "rigid": run(0, 1, gap, whole),
    }


def records():
    return [
        {
            "emitted": candidate(),
            "procedure": candidate(),
            "winner": "emitted" if j % 2 else "procedure",
        }
        for j in range(7)
    ]


def test_initial_contact_stays_in_pair_denominator():
    rows = records()
    rows[0]["emitted"] = {"initial": 3}
    rows[1]["procedure"] = {"initial": 1}
    assert not qualifies(rows[0]["emitted"], "original")
    assert not qualifies(rows[1]["procedure"], "rigid")
    out = tables(rows)
    a, b = out["generated_zone_pairs.csv"][-2:]
    assert a["n"] == b["n"] == 7
    assert a["both"] == b["both"] == 5
    assert a["first_only"] == a["second_only"] == 1
    assert b["first_only"] == 2 and b["second_only"] == 0


def test_gate_counts_joint_gains_and_vetoes_global_fallback():
    rows = records()
    for j in range(4):
        rows[j]["emitted"] = candidate(0.101)

    def gate():
        return tables(rows)["generated_zone_gate.csv"][0]

    assert gate()["gain"] == 3 and gate()["advance"]
    rows[2]["emitted"] = candidate(0.101, 1)
    assert gate()["gain"] == 3 and not gate()["advance"]
    for row in rows:
        row.update(emitted=candidate(collision=0), procedure=candidate(collision=0))
    assert gate()["rigid"] == 7 and gate()["gain"] == 0 and not gate()["advance"]

from experiments.structure.fit_reflection import fit


def test_frequency_counts_asymmetry_and_requires_support():
    def row(n, paired):
        return {
            "panels": {"b": n, "a": n, "c": 2},
            "links": [["a", "b"]] if paired else [],
        }

    yes = row(5, True)
    no = row(5, False)
    assert fit([yes] * 7) == []
    assert fit([yes] * 8 + [no]) == []
    assert fit([yes] * 9 + [no] + [row(4, True)] * 7) == [["a", "b", 5, 9, 10]]

from trace_donor_geometry import summary


def test_chord_decomposition_and_paired_change():
    def item(stable):
        x = [[100, 90], [80, 80]]
        return {
            "ref": x,
            "given": [[95, 88], [81, 81]],
            "free": [[95 if stable else 85, 80], [81, 81]],
            "modal": False,
            "stable": stable,
            "role": True,
        }

    r = summary([{"rank": 1, "items": [item(True), item(False)]}])
    a = r["summary.csv"][0]
    assert (a["bias_um"], a["chord_um"], a["bend_um"]) == (-5000, -2000, -3000)
    assert r["pairs.csv"][0]["free_minus_given_um"] == -5000
    assert r["pairs.csv"][1]["free_minus_given_um"] == 5000

from paper.plot_closure_transfer import read


def test_shared_measurements():
    cells = {(r["group"], r["stage"], r["arm"]): r for r in read("chord_transfer")}
    assert len(cells) == 24
    for (k, s, m), r in cells.items():
        assert int(r["common"]) <= int(r["valid"]) <= int(r["n"])
        assert int(r["ready"]) <= int(r["length"]) <= int(r["valid"])
        assert (
            abs(
                int(r["frame_micro"]) * 2
                - int(r["axial_micro"])
                - int(r["cross_micro"])
            )
            <= 2
        )
        if k == "eligible" and m == "free":
            assert int(r["seams"]) == 3927
        if k == "miss" and m == "free":
            assert int(r["seams"]) == 1694
        if k == "image" and m == "free":
            assert int(r["seams"]) == 212
    for z in read("chord_transfer_pairs"):
        a, b = [cells[z["group"], z["stage"], k] for k in (z["arm"], "free")]
        if z["metric"] == "frame":
            assert (
                abs(
                    int(z["delta_micro"])
                    - int(a["frame_micro"])
                    + int(b["frame_micro"])
                )
                <= 1
            )
        else:
            assert (
                abs(
                    int(z["delta_micro"])
                    - (int(z["broken"]) - int(z["fixed"])) * 1e6 / int(z["common"])
                )
                <= 0.51
            )
        if z["common"] == z["n"]:
            assert int(z["fixed"]) - int(z["broken"]) == int(b["over"]) - int(a["over"])

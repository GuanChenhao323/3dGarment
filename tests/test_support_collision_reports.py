from paper.plot_closure_transfer import read


def test_reference_outline_groups():
    rows = read("support_collision")
    assert len(rows) == 4
    data = {
        (r["group"], r["unit"]): {
            k: int(v) for k, v in r.items() if k not in ("group", "unit")
        }
        for r in rows
    }
    for g, n in (("collision", 57), ("other", 112)):
        links, designs = (data[g, k] for k in ("links", "designs"))
        assert (
            links["total"]
            == n
            == links["segment_large"] + links["small"] + links["negligible"]
        )
        assert designs["total"] <= 58
        assert all(0 <= designs[k] <= min(links[k], designs["total"]) for k in links)
        for z in (links, designs):
            assert z["outline_only"] <= z["segment_large"]
            assert z["phase"] <= min(z["negligible"], z["chamfer_visible"])
            assert z["chamfer_large"] <= z["chamfer_visible"] <= z["total"]
            assert z["support_large"] <= z["total"]

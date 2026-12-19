from rooted_strata import groups


def test_median_only_among_complete_designs():
    def item(n, complete):
        return {
            "size": n,
            "complete": complete,
            "familiar": False,
            "ease": True,
            "nonmodal": False,
        }

    g = dict(groups([item(1, True), item(2, True), item(8, False), item(8, False)]))
    assert len(g["complete"]) == 2 and len(g["at_most_median"]) == 1
    assert not g["familiar"] and len(g["no_nonmodal"]) == 2

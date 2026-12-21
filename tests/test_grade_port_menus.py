from experiments.structure import grade_port_menus as g


def test_pick_can_harm_and_oracle_cannot():
    options = [(2, 1), (3, 4), (4, 5)]
    z = g.measure(options, 3, (2, 1))
    assert z["changed"] and z["graph_fall"] and z["contour_fall"] and z["graph_4"]
    a = g.measure(options, 3, (4, 5))
    assert not a["graph_chosen"] and not a["graph_2"] and a["contour_4"]
    assert g.measure(options, 3, (3, 9))["graph_rise"]
    assert not g.measure(options[:1], 3, (3, 9))["changed"]

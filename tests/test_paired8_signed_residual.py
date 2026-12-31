from experiments.structure.paired8_signed_residual import possible


def scene(r, flag=0):
    a = ("a", 0)
    b = ("b", 0)
    return [
        {
            a: (a, b, (1, flag), ("gather", True, r, 100)),
            b: (b, a, (1, flag), ("gather", False, r, 100)),
        }
    ]


def test_same_map_for_two_checks():
    a = ("a", 0)
    b = ("b", 0)
    src = scene(1.5)
    panels = {"a": "a", "b": "b"}
    edges = {a: a, b: b}
    x = possible(src, scene(1.5), {a: 150, b: 100}, panels, edges)
    assert all(x.values())
    x = possible(src, scene(1.5), {a: 100, b: 150}, panels, edges)
    assert x["commands"] == x["residual"] == 1
    assert x["together"] == x["panel_residual"] == 0
    assert not any(
        possible(src, scene(1.5, 1), {a: 150, b: 100}, panels, edges).values()
    )


def test_component_injectivity():
    a = ("a", 0)
    b = ("b", 0)
    parts = scene(1.5) + scene(1.5)
    x = possible(parts, scene(1.5) + scene(1.9), {a: 150, b: 100}, {}, {})
    assert x["signed"] and not x["together"] and not x["commands"]

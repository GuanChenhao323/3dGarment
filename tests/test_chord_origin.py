from experiments.structure import chord_origin as c


def test_sewn_order_reversal_and_flip():
    k = "p000"
    sizes = {k: 5}
    edges = [((k, 0), (k, 3), 1), ((k, 1), (k, 2), 0)]
    seq = c.encode(sizes, edges)
    m = {(k, i): (k, (i + 3) % 5) for i in range(4)}
    out, after, n = c.rotate(seq, m)
    assert n == 1 and all(a == b for a, b in after.items())
    assert c.support.shape(out)[1] == sorted((m[a], m[b], f) for a, b, f in edges)
    assert c.rotate(out, after) == (out, after, 0)

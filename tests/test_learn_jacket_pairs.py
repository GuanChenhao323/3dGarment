from itertools import combinations

import numpy as np
from learn_jacket_pairs import select


def test_cardinality_with_negative_scores():
    nodes = [(c, 0) for c in "abcdef"]
    pairs = list(combinations(nodes, 2))
    weights = {("a", "b"): -1, ("a", "c"): -2, ("b", "d"): -3}
    scores = np.array([weights.get((a[0], b[0]), -100) for a, b in pairs])
    assert select(pairs, scores, 2) == [[["a", 0], ["c", 0]], [["b", 0], ["d", 0]]]

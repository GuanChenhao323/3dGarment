import torch
from diverse_prefix import FREE, NEXT, OPEN, VOCAB, WIDTH, prune


def test_quota_displaces_only_redundant_candidates_and_refills():
    v = torch.full((1, WIDTH, VOCAB), -torch.inf)
    v[0, :, FREE] = torch.arange(WIDTH).float()
    v[0, 0, NEXT] = -1
    v[0, 1, OPEN] = -2
    states = torch.zeros(WIDTH, 4, dtype=torch.long)
    probs, ix = prune(v, states)
    assert probs.tolist() == [[7, 6, 5, 4, 3, 2, -1, -2]]
    assert (ix % VOCAB).tolist() == [[FREE] * 6 + [NEXT, OPEN]]
    assert prune(v, states, WIDTH)[0].tolist() == [[7, 6, 5, 4, 3, 2, 1, 0]]


def test_quota_never_resurrects_invalid_hypotheses():
    v = torch.full((2, WIDTH, VOCAB), -torch.inf)
    v[0, 0, FREE] = 1
    v[1, 2, OPEN] = 2
    probs, ix = prune(v, torch.zeros(2 * WIDTH, 4, dtype=torch.long))
    assert probs.isfinite().sum(1).tolist() == [1, 1]
    assert (ix[:, 0] % VOCAB).tolist() == [FREE, OPEN]

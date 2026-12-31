"""One binary construction decision for every typed panel and seam variable."""

import math

import torch
from train_typed_links import pool

ARMS = ("shared", "independent", "structure")


def initial(keys, vocab, parent):
    shift = [
        0.0 if not v else 0.4 if len(k) == 1 else 0.15 * min(len(v), 4)
        for k, options in zip(keys, vocab, strict=True)
        for v in options
    ]
    return torch.tensor(shift, dtype=torch.float32)[parent]


def extend(net, shift):
    if len(net.group) != len(shift):
        raise ValueError("Option count")
    net.register_parameter("contrast", torch.nn.Parameter(shift.clone()))
    return net


def distributions(z, d, groups, n):
    both = torch.cat([z - d, z + d], 0)
    normalized = both - pool(both, groups, n).index_select(1, groups)
    return normalized.view(2, len(z), -1)


def average(log_probs):
    return torch.logaddexp(*log_probs.unbind(0)) - math.log(2)


def likelihood(p, arm):
    if arm == "independent":
        return average(p).sum(1)
    if arm in ("shared", "structure"):
        return average(p.sum(2))
    raise ValueError("Unknown mixture")


def loss(net, x, labels, idx, arm, parent, n):
    y = labels["marginal" if arm == "structure" else "typed"][idx]
    z = net.net(x)
    logp = distributions(z, net.contrast, net.group, y.shape[1])
    if arm == "structure":
        logp = pool(logp.flatten(0, 1), parent, n).view(2, len(idx), n)
    selected = logp.gather(2, y.expand(2, -1, -1))
    return -likelihood(selected, arm).mean()

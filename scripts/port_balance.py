"""A local upper bound for likelihood training under exact port coverage."""

from collections import defaultdict

import torch


def segment(x, index, n):
    """Row-wise logsumexp over nonempty segments."""
    j = index.expand(x.size(0), -1)
    shift = x.new_full((x.size(0), n), -torch.inf)
    shift.scatter_reduce_(1, j, x.detach(), "amax")
    m = (x - shift.index_select(1, index)).exp()
    return shift + torch.zeros_like(shift).scatter_add_(1, j, m).log()


def count_terms(keys, vocab):
    if len(keys) != len(set(keys)) or len(keys) != len(vocab):
        raise ValueError("Duplicate or missing groups")
    panel = {}
    incident = defaultdict(list)
    group = []
    counts = []
    bins = []
    for j, (k, opts) in enumerate(zip(keys, vocab, strict=True)):
        if len(k) not in (1, 2) or not opts or opts[0]:
            raise ValueError("Bad group")
        a = {}
        for v in opts:
            t = sum(v) if len(k) == 1 else len(v) * (2 if k[0] == k[1] else 1)
            if t not in a:
                a[t] = len(counts)
                counts.append(t)
            group.append(j)
            bins.append(a[t])
        if len(k) == 1:
            panel[k[0]] = a
        else:
            for name in sorted(set(k)):
                incident[name].append(a)
    if not panel or incident.keys() - panel.keys():
        raise ValueError("Unknown panel")
    return (
        panel,
        incident,
        torch.tensor(group),
        torch.tensor(bins),
        torch.tensor(counts),
    )


def compile_layers(panel, incident):
    # State is the number of unassigned ports left on a panel.
    names = list(panel)
    starts = []
    current = {}
    for p in names:
        current[p] = {}
        for t, j in panel[p].items():
            current[p][t] = len(starts)
            starts.append(j)
    depth = max(len(incident[p]) for p in names)
    layers = []
    for i in range(depth):
        src, choice, dst = [], [], []
        offset = 0
        for p in names:
            edges = incident[p]
            step = edges[i] if i < len(edges) else {0: -1}
            cap = sum(max(g) for g in edges[i + 1 :])
            after = {}
            for k, j in current[p].items():
                for u, b in step.items():
                    left = k - u
                    if 0 <= left <= cap:
                        if left not in after:
                            after[left] = offset
                            offset += 1
                        src.append(j)
                        choice.append(b + 1)
                        dst.append(after[left])
            current[p] = after
        layers.append(
            (torch.tensor(src), torch.tensor(choice), torch.tensor(dst), offset)
        )
    return torch.tensor(starts), layers, torch.tensor([current[p][0] for p in names])


class PortBalance:
    def __init__(self, keys, vocab):
        panels, links, self.group, self.bins, self.count = count_terms(keys, vocab)
        self.num = len(keys)
        self.starts, self.layers, self.ends = compile_layers(panels, links)
        self.matrix = torch.tensor(
            [
                [int(k == (p,)) if len(k) == 1 else -int(p in k) for k in keys]
                for p in panels
            ]
        )

    def validate(self, y):
        if y.shape[1] != self.num or not torch.equal(
            self.group[y], torch.arange(self.num).expand_as(y)
        ):
            raise ValueError("Invalid group choices")
        for a in y.split(256):
            if (self.count[self.bins[a]].float() @ self.matrix.T.float()).any():
                raise ValueError("Invalid target balance")

    def events(self, logq):
        mass = segment(logq, self.bins, len(self.count))
        v = mass.index_select(1, self.starts)
        pads = torch.cat([mass.new_zeros((len(mass), 1)), mass], dim=1)
        for src, choice, dst, n in self.layers:
            v = segment(v.index_select(1, src) + pads.index_select(1, choice), dst, n)
        return v.index_select(1, self.ends)

    def objective(self, z, y):
        logq = z - segment(z, self.group, self.num).index_select(1, self.group)
        raw = -logq.gather(1, y).sum(1)
        adj = 0.5 * self.events(logq).sum(1)
        return raw, raw + adj

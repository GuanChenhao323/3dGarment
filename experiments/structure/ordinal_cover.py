"""Transport complete stitch bundles through ordinal edge references before cover."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
from boundary_bundles import compile_actions
from decode_boundary_bundles import Decoder
from plan_typed_links import attach

from experiments.structure import audit_edit_margin as audit

ARMS = ("rank", "split")


def positions(mask):
    return tuple(i for i, b in enumerate(mask) if b)


def expand(k, links, ports):
    return tuple((ports[k[0]][i], ports[k[1]][j], f) for i, j, f in links)


def histogram(keys, vocab, labels):
    """Observed joint ranks conditional on each source option, including loops."""
    offsets = np.cumsum([0, *map(len, vocab)])
    lookup = [Counter() for _ in range(offsets[-1])]
    columns = {k[0]: j for j, k in enumerate(keys) if len(k) == 1}
    index = {p: [positions(v) for v in vocab[j]] for p, j in columns.items()}
    for row in labels:
        if (
            len(row) != len(keys)
            or np.any(row < offsets[:-1])
            or np.any(row >= offsets[1:])
        ):
            raise ValueError("Bad label")
        active = np.flatnonzero(row != offsets[:-1])
        ports = {p: index[p][row[j] - offsets[j]] for p, j in columns.items()}
        for j in active:
            k = keys[j]
            if len(k) != 2:
                continue
            t = row[j]
            source = vocab[j][t - offsets[j]]
            ranks = tuple(
                (ports[k[0]].index(a), ports[k[1]].index(b), flip)
                for a, b, flip in source
            )
            if expand(k, ranks, ports) != source:
                raise ValueError("Training round-trip")
            lookup[t][ranks] += 1
    return lookup


class Ordinal:
    def __init__(self, keys, vocab, labels):
        self.keys = keys
        self.base = vocab
        self.offsets = np.cumsum([0, *map(len, vocab)])
        hist = histogram(keys, vocab, labels)
        self.rank = []
        parents = []
        freq = []
        for start, k, options in zip(self.offsets[:-1], keys, vocab, strict=True):
            choices = []
            for j, v in enumerate(options):
                if len(k) == 1:
                    d = sum(v)
                    counter = {(1,) * d + (0,) * (len(v) - d): 1}
                else:
                    counter = hist[start + j] if v else {(): 1}
                if not counter:
                    raise ValueError("No training variant")
                for variant, count in sorted(counter.items()):
                    choices.append(variant)
                    parents.append(start + j)
                    freq.append(count / sum(counter.values()))
            self.rank.append(choices)
        self.mapping = np.asarray(parents)
        self.logfreq = np.log(freq)
        if not np.allclose(np.bincount(self.mapping, weights=freq), 1):
            raise ValueError("Mass is not preserved")
        self.decoder = Decoder(keys, self.rank)
        self.info = {
            "absolute": int(self.offsets[-1]),
            "variants": len(parents),
            "ambiguous": sum(len(h) > 1 for h in hist),
            "examples": sum(sum(h.values()) for h in hist),
        }

    def transport(self, picks):
        chosen = self.decoder.offsets[:-1] + np.asarray(picks)
        original = (self.mapping[chosen] - self.offsets[:-1]).tolist()
        source = {
            k: v[i] for k, v, i in zip(self.keys, self.base, original, strict=True)
        }
        ports = {k[0]: positions(v) for k, v in source.items() if len(k) == 1}
        rank = {}
        actual = {}
        moved = outside = 0
        for k, v, ix, opts in zip(self.keys, self.rank, picks, self.base, strict=True):
            r = rank[k] = v[ix]
            if len(k) == 1:
                actual[k] = source[k]
            else:
                actual[k] = expand(k, r, ports)
                outside += int(actual[k] not in opts)
                for (a, b, f), (c, d, g) in zip(actual[k], source[k], strict=True):
                    if f != g:
                        raise ValueError("Operand direction changed")
                    moved += int(a != c) + int(b != d)
        return original, rank, actual, {"moved": moved, "outside": outside}

    def attach_view(self, values, indices, bank, raw):
        opts = []
        for k, group, j in zip(self.keys, self.base, indices, strict=True):
            view = list(group)
            view[j] = values[k]
            opts.append(view)
        obj = SimpleNamespace(keys=self.keys, vocab=opts, offsets=self.offsets)
        p = attach(
            obj, {"picks": indices, "actions": compile_actions(values)}, bank, raw
        )
        audit.graph(p)
        return p

    def solve(self, z, bank, raw, arm):
        if arm not in ARMS:
            raise ValueError("Unexpected policy")
        scores = z[self.mapping].astype(float)
        if arm == "split":
            scores += self.logfreq
        v = self.decoder.decode(scores)["joint"]
        if "failure" in v:
            return v
        if v["mismatch"]:
            raise ValueError("Not an exact cover")
        indices, rank, actual, report = self.transport(v["picks"])
        base = self.attach_view(rank, indices, bank, raw)
        plan = self.attach_view(actual, indices, bank, raw)
        if base["actions"] != v["actions"] or any(
            base[k] != plan[k] for k in ("slots", "operations", "mode")
        ):
            raise ValueError("Rank expansion changed commands")
        plan.update(rank_picks=v["picks"], regret=v["regret"], **report)
        return plan

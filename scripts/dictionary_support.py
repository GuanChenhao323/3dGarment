"""Exact support of training numbers with fixed local Typed structures and command classes."""

import math
from collections import defaultdict
from copy import copy
from itertools import pairwise

import numpy as np
from audit_ordered_instructions import quality
from boundary_bundles import train_rows
from ordered_dictionary import Join, find
from predict_stitch_program import digest, read
from read_bundle_roles import emit
from train_typed_links import label_row


class Samples:
    def __init__(self, entry, rows):
        self.types, med, n = entry
        self.ids, logs = zip(*rows, strict=True)
        if n != len(rows) or np.median(logs, axis=0).tolist() != list(med):
            raise ValueError("Wrong vector population")
        self.logs = np.asarray([med, *logs], dtype=float)
        self.values = np.zeros_like(self.logs)
        for j, c in enumerate(self.types):
            if c:
                self.values[:, j] = [
                    emit((c - 2 if c > 4 else c, t), 0)[2] for t in self.logs[:, j]
                ]

    def source(self, i):
        return -1 if not i else self.ids[i - 1]

    def choose(self, req):
        good = np.ones_like(self.values, dtype=bool)
        low = self.logs[0].copy()
        endpoints = []
        for j, (kind, _, t, r) in enumerate(req):
            if kind == "seam_equal":
                endpoints.append(None)
                continue
            c = int(kind == "ease")
            vals = self.values[:, j]
            good[:, j] = abs(vals - t) * r / (t + c) <= 3
            lo, hi = int(vals.argmin()), int(vals.argmax())
            if good[0, j]:
                endpoints.append([-1, -1])
            elif good[:, j].any():
                i = int(good[:, j].argmax())
                low[j] = self.logs[i, j]
                endpoints.append([self.source(i)] * 2)
            else:
                if t < vals[lo] or t > vals[hi]:
                    return 0, None
                low[j] = math.log1p(t) if c else math.log(t)
                endpoints.append([self.source(lo), self.source(hi)])
        ok = good.all(axis=1)
        if ok.any():
            i = int(ok.argmax())
            return (4 if i == 0 else 3), {
                "log": self.logs[i].tolist(),
                "row": self.source(i),
            }
        return (2 if good.any(axis=0).all() else 1), {
            "log": low.tolist(),
            "bounds": endpoints,
        }


def recover(data, paired, lib, expected_data, paired_hash):
    if (
        digest(data / "protocol.json") != expected_data
        or digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Unexpected training labels")
    keys, vocab, y, offsets = train_rows(data, paired, {"paired": paired_hash}, 10000)
    dec = lib.dec
    if keys != dec.keys or vocab != dec.vocab:
        raise ValueError("Different dictionary")
    labels = np.load(data / "program.npy", allow_pickle=False)
    choices = y.numpy()
    index = {k: g for g, k in enumerate(keys)}
    bag = defaultdict(list)
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        seq = f["steps"][:, 0]
        for i, (a, b) in enumerate(pairwise(offsets)):
            selected = [
                v[j] for v, j in zip(vocab, choices[i] - dec.offsets[:-1], strict=True)
            ]
            for k, t, logs in label_row(keys, selected, seq[a:b], labels[a:b]):
                bag[int(choices[i, index[k]]), t].append((i, logs))
    result = {}
    for col, entries in enumerate(lib.bank):
        for h, entry in enumerate(entries):
            result[col, h] = Samples(entry, bag.pop((col, tuple(entry[0]))))
    if bag or sum(len(s.ids) for s in result.values()) != 181942:
        raise ValueError("Missing occurrence")
    return result


def upgrade(join, required, lib, samples):
    for key, (level, col, h) in list(join.scores.items()):
        if level == 4:
            join.scores[key] = (4, col, (h, None))
            continue
        if level < 3:
            del join.scores[key]
            continue
        (a, src), (b, dst) = key
        best = 0
        for c, t, edges in lib.links[a == b, a, tuple(sorted(src))]:
            labels = {}
            for i, j, (_, _, flip, q) in zip(src, dst, required, strict=True):
                peer, f, mark = edges[a, i]
                if peer != (b, j) or f != flip or quality(mark, q) < 3:
                    break
                labels[min((a, i), peer)] = q
            else:
                g = lib.dec.groups[c]
                option = lib.dec.vocab[g][c - lib.dec.offsets[g]]
                req = [labels[lib.dec.keys[g][0], i] for i, _, _ in option]
                score, proof = samples[c, t].choose(req)
                if score == 4:
                    raise ValueError("Missed median")
                if score > best:
                    best = score
                    join.scores[key] = (score, c, (t, proof))
                if best == 3:
                    break
        if not best:
            del join.scores[key]


def test_support(lib, target, truth, mode, samples, cap=10000):
    sizes, marks = target
    ports = {u: tuple(i for i in range(n) if (u, i) in marks) for u, n in sizes.items()}
    domains = {u: lib.states(u, n, ports[u], mode) for u, n in sizes.items()}
    req = defaultdict(list)
    for (u, i), ((v, j), f, q) in sorted(marks.items()):
        if u <= v:
            req[u, v].append((i, j, f, q))
    joins = []
    for (u, v), edges in sorted(req.items(), key=lambda kv: -len(kv[1])):
        join = Join(lib, u, v, edges, domains)
        upgrade(join, edges, lib, samples)
        joins.append(join)
        join.filter(domains, 1)
        if not domains[u] or not domains[v]:
            return {"level": 0, "nodes": 0}
    visits = [0]
    for k in (3, 2, 1):
        try:
            hit = find(domains.copy(), joins, k, visits, cap)
        except TimeoutError:
            return {"level": -1, "nodes": visits[0]}
        if not hit:
            continue
        active = copy(lib)
        active.bank = lib.bank.copy()
        picks = []
        evidence = []
        for e in joins:
            col, (h, proof) = e.pick(hit)
            picks.append((col, h))
            if proof is not None:
                active.bank[col] = lib.bank[col].copy()
                types, _, n = lib.bank[col][h]
                active.bank[col][h] = [types, proof["log"], n]
                evidence.append([col, h, proof])
        witness = active.materialize(hit, picks, truth, mode, 4)
        return {
            "level": k,
            "nodes": visits[0],
            "witness": witness,
            "evidence": evidence,
        }
    return {"level": 0, "nodes": visits[0]}

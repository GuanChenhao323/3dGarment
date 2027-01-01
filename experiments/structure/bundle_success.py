"""Select intact instructions by estimating whole-bundle success on image neighbors."""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from boundary_bundles import compile_actions, encode
from predict_stitch_program import digest, read
from read_bundle_roles import named_keys
from scipy.special import softmax
from seam_fragments import signature

from experiments.structure import receiver_joint_choice as previous
from experiments.structure import transition_vocabulary as vocabulary
from sewable.gen.train import target_of

old = previous.old
base = vocabulary.pred.pred.base
store = previous.store
SPEC = Path("docs/bundle-success.md")
STUDY = "bundle_success"
ARMS = ("locked", "local", "shared", "shift")


class Book:
    def __init__(self, c, rows, medians):
        self.c = c
        self.logs = np.array(sorted({tuple(v) for _, v, _ in rows} | set(medians)))
        self.physical = old.values(c, self.logs)
        if len(self.logs) == 1:
            return
        self.members = defaultdict(list)
        for i, (r, _, _) in enumerate(rows):
            self.members[r].append(i)
        self.ids = np.array(sorted(self.members))
        self.amounts = np.array([v for _, v, _ in rows])
        self.lengths = np.array([l for _, _, l in rows])

    def winners(self, similarity):
        if len(self.logs) == 1:
            return 1.0, np.array([0])
        ids = self.ids[np.argsort(-similarity[self.ids], kind="stable")[:32]]
        which = []
        weights = []
        for j, i in enumerate(ids):
            hits = self.members[i]
            which.extend(hits)
            weights.extend([(len(ids) - j) / len(hits)] * len(hits))
        table = old.covered(self.c, self.logs, self.amounts[which], self.lengths[which])
        if not table.any(0).all():
            raise ValueError("Training choices not covered")
        scores = table @ np.array(weights)
        mass = float(scores.max())
        return min(1.0, mass / (len(ids) * (len(ids) + 1) / 2)), np.flatnonzero(
            scores >= mass - 1e-10
        )

    def resolve(self, center, winners):
        q, ids = winners
        if len(ids) > 1:
            median = old.values(self.c, [center])
            j = ids[np.abs(self.physical[ids] - median).max(1).argmin()]
        else:
            j = ids[0]
        return q, self.logs[j].tolist()


def index(s, m, data, paired):
    source = paired / "program.train.jsonl"
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        seq = z["steps"][:, 0]
        offsets = z["offsets"]
    labels = np.load(data / "program.npy", allow_pickle=False)
    ids = {
        (k, v): int(a + i)
        for k, opts, a in zip(s.keys, s.vocab, s.offsets[:-1], strict=True)
        for i, v in enumerate(opts)
    }
    grouped = defaultdict(list)
    for t, ((a, b), item) in enumerate(
        zip(pairwise(offsets), records(source), strict=True)
    ):
        obj = json.loads(target_of(item))
        h = encode(obj)
        if item["split"] != "train" or compile_actions(h) != seq[a:b].tolist():
            raise ValueError("Swapped row")
        for k, c, v, L in old.lengths(obj, h, labels[a:b]):
            grouped[ids[k, h[k]], c].append((t, v, L))

    local = {}
    pools = defaultdict(list)
    medians = defaultdict(set)
    for idx, entries in enumerate(m["bank"]):
        for j, (label, center, n) in enumerate(entries):
            c = tuple(label)
            rows = grouped.pop((idx, c))
            if (
                len(rows) != n
                or len({r[0] for r in rows}) != n
                or np.median([r[1] for r in rows], axis=0).tolist() != center
            ):
                raise ValueError("Training inventory mismatch")
            local[idx, j] = Book(c, rows, [tuple(center)])
            pools[c].extend(rows)
            medians[c].add(tuple(center))
    if grouped or t != 9999 or sum(len(b.logs) for b in local.values()) != 42616:
        raise ValueError("Changed training inventory")
    return local, {c: Book(c, rows, medians[c]) for c, rows in pools.items()}


def positions(s, p):
    masked = {}
    ids = {}
    for k, opts, j, start in zip(
        s.keys, s.vocab, p["picks"], s.offsets[:-1], strict=True
    ):
        if j:
            masked[k] = opts[j]
            ids[k] = int(start + j)
    tags = named_keys([k for k in masked if len(k) == 1], masked, p["stitches"])
    pieces = defaultdict(dict)
    for h, (x, y, w, i, j) in enumerate(tags):
        t = next(t for t, e in enumerate(w) if e[:2] == (i, j))
        pieces[ids[x, y]][t] = h
    return {k: [d[j] for j in range(len(d))] for k, d in pieces.items()}


def predict(s, bank, starts, raw, plan, books, sim):
    local, shared = books
    cached = {}
    out = []
    for idx, pos in positions(s, plan).items():
        a, b = starts[idx : idx + 2]
        probability = softmax(raw[a:b].astype(float))
        current = int(probability.argmax())
        entries = bank[idx]
        if old.commands(*entries[current][:2]) != [plan["operations"][i] for i in pos]:
            raise ValueError("Wrong emitted label")
        rows = []
        for j, (label, center, n) in enumerate(entries):
            c = tuple(label)
            entry = local[idx, j]
            same = entry.resolve(center, entry.winners(sim[0]))
            neighbors = []
            for t in (0, 1):
                if (c, t) not in cached:
                    cached[c, t] = shared[c].winners(sim[t])
                neighbors.append(shared[c].resolve(center, cached[c, t]))
            rows.append([same, *neighbors])
        winners = [
            max(
                range(len(entries)),
                key=lambda j, t=t, probability=probability, rows=rows: (
                    probability[j] * rows[j][t][0]
                ),
            )
            for t in range(3)
        ]
        out.append(
            {
                "idx": idx,
                "slots": pos,
                "orig": current,
                "probs": probability.tolist(),
                "votes": rows,
                "selected": [current, *winners],
            }
        )
    return out


def reconstruct(s, bank, plan, rows):
    slots = positions(s, plan)
    if list(slots) != [r["idx"] for r in rows]:
        raise ValueError("Wrong addresses")
    results = {k: [None] * len(plan["operations"]) for k in ARMS}
    for r in rows:
        idx = r["idx"]
        entries = bank[idx]
        probs = r["probs"]
        if (
            r["slots"] != slots[idx]
            or r["orig"] != int(np.argmax(probs))
            or not np.isclose(sum(probs), 1)
        ):
            raise ValueError("Bad probabilities")
        if [plan["operations"][h] for h in slots[idx]] != old.commands(
            *entries[r["orig"]][:2]
        ):
            raise ValueError("Changed plan")
        for k, j, t in zip(ARMS, r["selected"], (1, 0, 1, 2), strict=True):
            if j != (
                r["orig"]
                if k == "locked"
                else max(
                    range(len(entries)),
                    key=lambda i, t=t, r=r, probs=probs: probs[i] * r["votes"][i][t][0],
                )
            ):
                raise ValueError("Wrong choice")
            q, v = r["votes"][j][t]
            if not 0 < q <= 1:
                raise ValueError("Invalid estimate")
            for h, op in zip(slots[idx], old.commands(entries[j][0], v), strict=True):
                results[k][h] = op
    if any(None in v for v in results.values()):
        raise ValueError("Missing command")
    return results


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, scores, h = base.load_bank(
        root, features, data, serial, plain, tower, cells, vocabulary.pred.pred.FIT
    )
    cfg = read(root / old.STUDY / "protocol.json")
    if not (
        cfg["paired"] == h == digest(paired / "paired.json")
        and cfg["data"] == digest(data / "protocol.json")
        and cfg["training"] == old.config(paired)
        and cfg["code"] == digest(Path(old.__file__))
        and all(
            digest(data / x) == read(data / "protocol.json")["files"][x]
            for x in ("shapes.npz", "program.npy")
        )
    ):
        raise ValueError("Wrong inputs")
    raw = scores["height"][0]
    sim = previous.visual(root, features, tower, cells, h)
    s = old.pred.decoder(m)
    books = index(s, m, data, paired)
    starts = np.cumsum([0] + [max(1, len(e)) for e in m["bank"]])
    print("books", len(books[0]), len(books[1]), flush=True)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": h,
        "data": cfg["data"],
        "fit": vocabulary.pred.pred.FIT,
        "archives": {base.STUDY: vocabulary.pred.pred.CONTROL},
        "modules": [
            digest(Path(v.__file__))
            for v in (old, old.pred, base, previous, store, base.fit)
        ],
        "helpers": signature(
            (
                "train_regional_programs",
                "decode_regional_programs",
                "prepare_anonymous",
                "read_bundle_roles",
                "fit_stitch_address_table",
                "boundary_bundles",
                "probe_mate_length",
            )
        ),
    }

    def process(i, items, sig):
        p = items[0]["plans"]["height"]
        rows = predict(
            s,
            m["bank"],
            starts,
            raw[i - 1],
            p,
            books,
            (sim[i - 1], sim[(i - 1 + 250) % 500]),
        )
        reconstruct(s, m["bank"], p, rows)
        return {"rows": rows}

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in base.fit.ARGS:
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

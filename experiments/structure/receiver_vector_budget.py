"""Select complete numerical vectors using training receivers only, before grading."""

import argparse
import json
from collections import defaultdict
from itertools import islice, pairwise
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from boundary_bundles import compile_actions, encode
from fit_stitch_address_table import config
from predict_stitch_program import digest, read, record_json
from prepare_anonymous import declaration
from probe_mate_length import curve
from read_bundle_roles import emit, named_keys
from seam_fragments import signature
from train_typed_links import split_label

from experiments.structure import rank_observed_vectors as previous
from sewable.gen.train import target_of

SPEC = Path("docs/receiver-vector-budget.md")
STUDY = "receiver_vector_budget"
prior = previous.prior
pred = prior.pred
store = prior.store
BANK = prior.prior.BANK
ARMS = ("far", "fixed", "receiver")


def lengths(obj, h, labels):
    panels = {p["name"]: p for p in obj["panels"]}
    by_address = {}
    for (a, b, f), code in zip(obj["stitches"], obj["relations"], strict=True):
        u, v = tuple(a), tuple(b)
        rev = int(u > v)
        (p, i), (q, j) = sorted([u, v])
        role, z, _ = declaration(code)
        span = 0.0
        if role:
            x, t = (a, b)[1 - code[1]]
            span = float(curve(panels[x], t).length())
            if not np.isfinite(span) or span < 0:
                raise ValueError("Invalid receiver")
        by_address[p, q, i, j, 2 * rev + f] = (role, float(np.float32(z)), span)
    starts = {}
    cursor = 0
    for p, item in panels.items():
        starts[p] = cursor
        cursor += len(item["edges"]) + 1
    if cursor != len(labels) or len(by_address) != len(obj["stitches"]):
        raise ValueError("Missing address")
    for k, w in h.items():
        if len(k) != 2:
            continue
        p, q = k
        codes = []
        logs = []
        spans = []
        for i, j, f in w:
            c, z, length = by_address.pop((p, q, i, j, f))
            if tuple(labels[starts[p] + i]) != (c, z):
                raise ValueError("Training amount alignment")
            codes.append(split_label(c, z))
            logs.append(z)
            spans.append(length)
        yield k, tuple(codes), tuple(logs), tuple(spans)
    if by_address:
        raise ValueError("Unused declaration")


def groups(data, paired, s, n):
    meta = read(data / "protocol.json")
    if (
        meta["paired"] != digest(paired / "paired.json")
        or meta["pilot"]
        or any(
            meta["files"][x] != digest(data / x) for x in ("shapes.npz", "program.npy")
        )
    ):
        raise ValueError("Changed training arrays")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        tokens = z["steps"][:, 0]
        offsets = z["offsets"]
    labels = np.load(data / "program.npy", allow_pickle=False)
    ids = {
        (k, v): int(a + i)
        for k, opts, a in zip(s.keys, s.vocab, s.offsets[:-1], strict=True)
        for i, v in enumerate(opts)
    }
    out = defaultdict(list)
    for (a, b), item in zip(
        pairwise(offsets[: n + 1]),
        islice(records(paired / "program.train.jsonl"), n),
        strict=True,
    ):
        obj = json.loads(target_of(item))
        h = encode(obj)
        if item["split"] != "train" or compile_actions(h) != tokens[a:b].tolist():
            raise ValueError("Program order drift")
        for k, c, v, L in lengths(obj, h, labels[a:b]):
            out[ids[k, h[k]], c].append((v, L))
    if n == 10000 and sum(len(c) * len(r) for (_, c), r in out.items()) != 301662:
        raise ValueError("Missing seam")
    return out


def values(codes, rows):
    # Equality has no numerical test. Ease uses one plus the cap.
    c = np.array(codes)
    return np.clip(np.exp(rows), np.where(c >= 3, 1.1, 1.0), np.where(c >= 3, 3.0, 1.5))


def covered(codes, candidates, rows, spans):
    x = values(codes, candidates)
    y = values(codes, rows)
    lengths = np.where(np.asarray(codes) == 0, 0.0, spans)
    if not np.isfinite(lengths).all() or np.any(lengths < 0):
        raise ValueError("Bad lengths")
    hits = np.ones((len(x), len(y)), dtype=bool)
    for j, k in enumerate(codes):
        if k and np.ptp(np.r_[x[:, j], y[:, j]]) > 0:
            hits &= np.abs(x[:, j, None] / y[:, j] - 1.0) * lengths[:, j] <= 3.0
    return hits


def choose(points, hits, budget):
    selected = [0]
    radius = np.full(len(points), np.inf)
    left = np.ones(hits.shape[1], bool)
    while len(selected) < min(len(points), budget):
        j = selected[-1]
        left &= ~hits[j]
        radius = np.minimum(radius, np.max(np.abs(points - points[j]), axis=1))
        gains = np.sum(hits & left, axis=1)
        gains[selected] = -1
        best = np.flatnonzero(gains == gains.max())
        selected.append(int(best[radius[best].argmax()]))
    return selected


def menus(c, center, pairs):
    rows, L = zip(*pairs, strict=True)
    L = np.asarray(L)
    far, pool = previous.select(rows, center)
    pts = np.array(pool)
    actual = covered(c, pts, rows, L)
    fixed = covered(c, pts, rows, np.broadcast_to(np.median(L, axis=0), L.shape))
    for arm, table in zip(ARMS, (actual, fixed, actual), strict=True):
        idx = list(range(len(far))) if arm == "far" else choose(pts, table, 15)
        best = int(table[idx].sum(axis=1).argmax())
        if len(idx) != len(far) or len(set(idx)) != len(idx):
            raise ValueError("Changed budget")
        stats = [
            len(idx),
            len(rows),
            int(actual[0].sum()),
            int(actual[idx[best]].sum()),
            int(actual[idx].any(axis=0).sum()),
        ]
        yield (
            arm,
            {"vectors": [list(pool[j]) for j in idx], "pick": best},
            stats,
            len(pool) > 15,
        )


def train(data, paired, s, m):
    grouped = groups(data, paired, s, 10000)
    books = {k: [] for k in ARMS}
    stats = {k: {a: np.zeros(5, dtype=int) for a in ARMS} for k in ("all", "limited")}
    for idx, entries in enumerate(m["bank"]):
        for arm in ARMS:
            books[arm].append([])
        for c, center, n in entries:
            pairs = grouped.pop((idx, tuple(c)))
            if (
                len(pairs) != n
                or np.median([p[0] for p in pairs], axis=0).tolist() != center
            ):
                raise ValueError("Changed frequency or median")
            for arm, entry, counts, limited in menus(c, center, pairs):
                books[arm][-1].append(entry)
                stats["all"][arm] += counts
                if limited:
                    stats["limited"][arm] += counts
    if grouped or any(x[0] != 13933 for x in stats["all"].values()):
        raise ValueError("Lost labels")
    return {
        "books": books,
        "stats": {
            k: {a: x.tolist() for a, x in row.items()} for k, row in stats.items()
        },
    }


def commands(types, logs):
    return [
        emit((c - 2 if c > 4 else c, v), 0) for c, v in zip(types, logs, strict=True)
    ]


def predict(s, bank, books, p):
    masked = {}
    keys = {}
    for k, opts, j, base in zip(
        s.keys, s.vocab, p["picks"], s.offsets[:-1], strict=True
    ):
        if j:
            masked[k] = opts[j]
            keys[k] = base + j
    tags = named_keys([k for k in masked if len(k) == 1], masked, p["stitches"])
    pieces = defaultdict(dict)
    for h, (x, y, w, i, j) in enumerate(tags):
        t = next(t for t, e in enumerate(w) if e[:2] == (i, j))
        pieces[x, y][t] = h
    out = {a: [None] * len(tags) for a in ARMS}
    for k, d in pieces.items():
        idx = keys[k]
        pos = [d[t] for t in range(len(d))]
        actual = [p["operations"][j] for j in pos]
        valid = [
            (t, c) for t, (c, v, _) in enumerate(bank[idx]) if commands(c, v) == actual
        ]
        if len(valid) != 1:
            raise ValueError("Ambiguous emitted training label")
        t, c = valid[0]
        for a in ARMS:
            entry = books[a][idx][t]
            ops = commands(c, entry["vectors"][entry["pick"]])
            for j, op in zip(pos, ops, strict=True):
                if (op and op[:2]) != (p["operations"][j] and p["operations"][j][:2]):
                    raise ValueError("Changed role")
                out[a][j] = op
    if any(None in ops for ops in out.values()):
        raise ValueError("Missing operation")
    return {"operations": out}


def run(root, paired, data, full, published, probe):
    store.old.private(root)
    path = root / "regional_fit/all/done.json"
    cfg = config(paired)
    if digest(path) != BANK:
        raise ValueError("Changed bank")
    m = read(path)
    s = pred.decoder(m)
    if probe:
        g = groups(data, paired, s, 32)
        for (idx, c), pairs in g.items():
            center = next(v for t, v, _ in m["bank"][idx] if tuple(t) == c)
            list(menus(c, center, pairs))
        print("training probe", len(g), flush=True)
        return
    folder = root / STUDY
    if not published:
        folder.mkdir(exist_ok=True)
    table = folder / "menus.json"
    if not full:
        trained = train(data, paired, s, m)
        if not published:
            record_json(table, trained)
        if read(table) != trained:
            raise ValueError("Training drift")
    elif digest(table) != read(folder / "protocol.json")["menus"]:
        raise ValueError("Different menus")
    trained = read(table)
    print(trained["stats"], flush=True)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": {pred.prior.base.STUDY: pred.prior.CONTROL},
        "paired": cfg["paired"],
        "bank": BANK,
        "training": cfg,
        "data": digest(data / "protocol.json"),
        "menus": digest(table),
        "modules": [
            digest(Path(mod.__file__)) for mod in (previous, prior, pred, store)
        ],
        "helpers": signature(
            (
                "train_typed_links",
                "read_bundle_roles",
                "boundary_bundles",
                "probe_mate_length",
                "fit_stitch_address_table",
                "prepare_anonymous",
            )
        ),
    }

    def process(i, items, sig):
        return predict(s, m["bank"], trained["books"], items[0]["plans"]["height"])

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "data"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published", "probe"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))

"""Recover observed numerical vectors without splitting the instructions of a panel pair."""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from seam_fragments import signature
from train_typed_links import label_row

from experiments.structure import rank_command_capacity as prior

base = prior.base
pred = prior.pred
store = prior.store
STUDY = "rank_observed_vectors"
SPEC = Path("docs/rank-observed-vectors.md")
ARCHIVES = {
    **prior.SOURCES,
    prior.STUDY: "15eadcf57c6f3a13d9c47bcb93ad2d954967e76c10c7cd1ee5b8d9e0ce27ecbb",
}


def select(rows, center, budget=15):
    # Append complete vectors. Sorting the distinct observations fixes all ties.
    points = np.asarray(sorted(set(rows) - {tuple(center)}))
    chosen = [tuple(center)]
    if len(points):
        radius = np.full(len(points), np.inf)
        while len(chosen) < budget:
            radius = np.minimum(radius, np.max(np.abs(points - chosen[-1]), axis=1))
            i = radius.argmax()
            if radius[i] <= 0:
                break
            chosen.append(tuple(points[i].tolist()))
    return chosen, chosen + sorted(set(rows) - set(chosen))


def rebuild(m, s, data, paired, cfg):
    keys, vocab, y, offsets = pred.prior.base.fit.reg.train_rows(
        data, paired, cfg, 10000
    )
    if keys != s.keys or vocab != s.vocab:
        raise ValueError("Vocabulary drift")
    where = {k: g for g, k in enumerate(keys)}
    if read(data / "protocol.json")["files"]["program.npy"] != digest(
        data / "program.npy"
    ):
        raise ValueError("Unsealed labels")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        tokens = z["steps"][:, 0]
    labels = np.load(data / "program.npy", allow_pickle=False)
    groups = defaultdict(list)
    for ids, (a, b) in zip(y.numpy(), pairwise(offsets), strict=True):
        row = [o[t] for o, t in zip(vocab, ids - s.offsets[:-1], strict=True)]
        for key, c, r in label_row(keys, row, tokens[a:b], labels[a:b]):
            groups[int(ids[where[key]]), c].append(tuple(r))
    banks = [[], []]
    for idx, options in enumerate(m["bank"]):
        target = [[], []]
        for c, logs, n in options:
            values = groups.pop((idx, tuple(c)))
            if len(values) != n or np.median(values, axis=0).tolist() != logs:
                raise ValueError("Changed declarations")
            for table, vecs in zip(target, select(values, logs), strict=True):
                table.extend((c, v, 1) for v in vecs)
        for bank, t in zip(banks, target, strict=True):
            bank.append(t)
    if groups:
        raise ValueError("Extra labels")
    return banks


def evaluate(s, banks, cats, p, tgt, old):
    src = old["values"]["legal_menu"]
    out = {
        "median": int(src == 4),
        "eligible": int(src == 3),
        "level": src,
        "new": int(src > 0 and old["values"]["exact_menu"] == 0),
    }
    witness = {}
    for k, bank, cat in zip(("compact", "observed"), banks, cats, strict=True):
        if src == 3:
            src, w = prior.flexible(s, bank, cat, p, tgt)
            if src not in (3, 4):
                raise ValueError("Lost direction")
            witness[k] = w
        out[k] = int(src == 4)
    return {"out": out, "witness": witness}


def tables(rows):
    result = []
    for g, n in (
        ("all", 500),
        ("unseen", 111),
        ("novel", 42),
        ("new", 124),
        ("short", 6),
    ):
        if g == "short":
            sub = [r["short"]["out"] for r in rows if "short" in r]
        else:
            sub = [
                r["out"]
                for r in rows
                if g == "all" or (r["out"]["new"] if g == "new" else r[g])
            ]
        if len(sub) != n:
            raise ValueError("Cohort changed")
        t = {
            k: sum(r[k] for r in sub)
            for k in ("median", "eligible", "compact", "observed")
        }
        result.append(
            {
                "group": g,
                "n": n,
                **t,
                "restored": t["observed"] - t["median"],
                "discarded": t["observed"] - t["compact"],
                "outside": t["eligible"] + t["median"] - t["observed"],
            }
        )
    x = result[0]
    if x["eligible"] != 178:
        raise ValueError("Changed baseline")
    go = int(2 * x["restored"] >= 178 and 10 * x["discarded"] <= x["restored"])
    return {
        "rank_observed_scores.csv": result,
        "rank_observed_gate.csv": [{"compact": go}],
    }


def run(root, paired, refs, data, full, published):
    torch.set_num_threads(1)
    store.old.private(root)
    path = root / "regional_fit/all/done.json"
    cfg = read(root / prior.STUDY / "protocol.json")
    if not (
        digest(path) == prior.prior.BANK
        and cfg["refs"] == digest(refs)
        and cfg["paired"] == digest(paired / "paired.json")
        and cfg["code"] == digest(Path(prior.__file__))
    ):
        raise ValueError("Archive drift")
    m = read(path)
    s = pred.decoder(m)
    banks = rebuild(m, s, data, paired, cfg)
    cats = [prior.catalog({**m, "bank": b}) for b in banks]
    lengths = [sum(map(len, b)) for b in [m["bank"], *banks]]
    print("vectors", lengths, flush=True)
    cohort = base.old.cohort(paired, refs)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "bank": cfg["bank"],
        "sizes": lengths,
        "training": digest(data / "protocol.json"),
        "modules": [digest(Path(mod.__file__)) for mod in (prior, base, pred, store)],
        "helpers": signature(
            (
                "train_typed_links",
                "boundary_bundles",
                "typed_capacity",
                "plan_typed_links",
                "audit_ordered_instructions",
                "score_rule_recovery",
            )
        ),
    }

    def process(i, items, sig):
        _, h, _, q, _, b = items
        if b["input"] != {k: sig[k] for k in prior.SOURCES}:
            raise ValueError("Unpaired case")
        ref = cohort[i - 1]
        tgt = prior.annotated(
            base.old.structure(json.loads(ref["geometry_text"])),
            truth=base.expected(*base.reference(ref)),
        )
        row = evaluate(s, banks, cats, h["plans"]["height"], tgt, b)
        if "short" in b:
            row["short"] = evaluate(s, banks, cats, q["plan"], tgt, b["short"])
        return {**row, "novel": b["novel"], "unseen": b["unseen"]}

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))

"""Measure coverage for panel tokens without taking away arbitrary edge sequences."""

import argparse
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, context, supervision
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from solve_shared_lengths import groups
from train_joint_assignment import strip

from sewable.gen.train import target_of


def words(tokens):
    context(tokens)
    result = []
    panel = []
    for t in strip(tokens):
        if t in (NEXT, END):
            result.append(tuple(panel))
            panel = []
        else:
            panel.append(t)
    return tuple(result)


def decode(seq):
    flat = [k for w in seq for k in (*w, NEXT)]
    flat[-1] = END
    context(flat)
    return flat


def live_pairs(ws):
    live = 0
    for w in ws:
        yield live, w
        live += w.count(OPEN) - w.count(CLOSE)
    if live:
        raise ValueError("Unclosed seam")


def compressed(ws, lexicon):
    # Known panels take one symbol. Literals use edge symbols and a panel delimiter.
    # A separate stop symbol is emitted after all panels.
    return [v for w in ws for v in ([lexicon[w]] if w in lexicon else [*w, NEXT])] + [
        END
    ]


def expand(seq, reverse):
    if not seq or seq[-1] != END:
        raise ValueError("Missing stop")
    ws = []
    pending = []
    for t in seq[:-1]:
        if t in reverse and not pending:
            ws.append(reverse[t])
        elif t == NEXT and len(pending) >= 3:
            ws.append(tuple(pending))
            pending = []
        elif t in (FREE, OPEN, CLOSE):
            pending.append(t)
        else:
            raise ValueError("Bad panel code")
    if pending or not ws:
        raise ValueError("Unfinished panel")
    return decode(ws)


def vocabulary(train, min_count):
    counts = Counter(w for ws in train for w in ws)
    return {
        w: CLOSE + 1 + i
        for i, w in enumerate(sorted(w for w, n in counts.items() if n >= min_count))
    }


def audit(ws, bank, lexicon, seen, pairs, interfaces):
    seq = compressed(ws, lexicon)
    if expand(seq, bank) != decode(ws):
        raise ValueError("Lost edge classes")
    return {
        "panels": len(ws),
        "symbols": sum(len(w) + 1 for w in ws),
        "compressed": len(seq),
        "literals": sum(w not in lexicon for w in ws),
        "all_words": int(all(w in lexicon for w in ws)),
        "all_pairs": int(all(v in pairs for v in pairwise(ws))),
        "all_interfaces": int(all(v in interfaces for v in live_pairs(ws))),
        "whole": int(ws in seen),
    }


def run(data, paired, archive, out, first):
    m = read(data / "protocol.json")
    a, files = inputs(archive, "all", "audit_prefix_addresses")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not a["paired"] == m["paired"] == digest(paired / "paired.json")
        or m["files"]["shapes.npz"] != digest(data / "shapes.npz")
        or read(paired / "paired.json")["val"]["geometry"]["sha256"]
        != digest(paired / "geometry.val.jsonl")
    ):
        raise ValueError("Stale archive")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        offsets = f["offsets"]
        steps = f["steps"][:, 0]
    if len(offsets) != 10001 or len(steps) != 843748:
        raise ValueError("Wrong training corpus")
    n = 8 if first else 500
    train = [
        words(steps[i:j].tolist())
        for i, j in pairwise(offsets[:129] if first else offsets)
    ]
    seen = set(train)
    pairs = {q for ws in train for q in pairwise(ws)}
    interfaces = {v for ws in train for v in live_pairs(ws)}
    out.mkdir(parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "anonymous_pattern",
                    "train_joint_assignment",
                    "draw_port_stream",
                    "audit_stitch_novelty",
                    "compare_vertex_transfer",
                    "solve_shared_lengths",
                    "direct_gather_mode",
                )
            ),
            "paired": m["paired"],
            "train": m["files"]["shapes.npz"],
            "archive": digest(archive / "all/done.json"),
            "first": first,
        },
    )
    stamp = digest(out / "protocol.json")
    cases = list(records(paired / "geometry.val.jsonl"))
    if len(cases) != 500:
        raise ValueError("Lost cases")
    rows = []
    for i, case in enumerate(cases[:n], 1):
        obj = json.loads(target_of(case))
        t = supervision({**obj, "relations": [0] * len(obj["stitches"])})[1]
        b = checked(archive, files, i)
        rows.append(
            {
                "source": stamp,
                "rank": i,
                "unseen": b["unseen"],
                "novel": b["novel"],
                "words": words(t),
            }
        )
    if not first and sum(r["novel"] for r in rows) != 62:
        raise ValueError("Wrong novel set")
    summary = []
    for threshold in (1, 5, 20):
        lex = vocabulary(train, threshold)
        bank = {v: k for k, v in lex.items()}
        name = f"min_{threshold}"
        size = 0
        for ws in train:
            seq = compressed(ws, lex)
            if expand(seq, bank) != decode(ws):
                raise ValueError("Changed training targets")
            size += len(seq)
        for r in rows:
            r[name] = audit(r["words"], bank, lex, seen, pairs, interfaces)
        for tag, g in [*groups(rows), ("new_order", [r for r in rows if r["novel"]])]:
            if g:
                summary.append(
                    {
                        "n": len(g),
                        "support": tag,
                        "method": name,
                        "vocab": len(lex),
                        "train_symbols": size,
                        **{k: sum(r[name][k] for r in g) for k in g[0][name]},
                    }
                )
    seals = {}
    for r in rows:
        path = out / f"case_{r['rank']:03d}.json"
        record_json(path, r)
        seals[path.name] = digest(path)
    finish(out, "first" if first else "all", seals, {"summary.csv": summary})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "paired", "archive", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

"""Rank whole groups of directed gather instructions on already generated seam pairs."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from audit_realized_graphs import named
from audit_stitch_novelty import records
from predict_stitch_program import digest, read

from experiments.structure import one_gather as ask
from sewable.gen.train import target_of

pred = ask.pred
SPEC = Path("docs/edit-scope-proposals.md")
STUDY = "edit_scope_proposals"
ARMS = ("panel", "hard", "pairs", "prior", "soft")


def key(e):
    return tuple(sorted(e))


def candidates(stream):
    present = defaultdict(int)
    counts = Counter()
    n = joins = gathers = 0
    for n, row in enumerate(stream, 1):
        groups = defaultdict(list)
        seen = set()
        for (a, b, _), op in zip(row["stitches"], row["relations"], strict=True):
            e = tuple(a), tuple(b)
            if key(e) in seen:
                raise ValueError("Training pair duplicated")
            seen.add(key(e))
            present[key(e)] |= 1 << (n - 1)
            joins += 1
            if op and op[0] == "gather" and op[2] > 1.1 + 1e-6:
                groups[op[2]].append((e[op[1]], e[1 - op[1]]))
                gathers += 1
        counts.update(tuple(sorted(g)) for g in groups.values())
    entries = {}
    for group, f in sorted(counts.items()):
        mask = present[key(group[0])]
        for e in group[1:]:
            mask &= present[key(e)]
        denom = mask.bit_count()
        if not 1 <= f <= denom <= n:
            raise ValueError("Invalid coverage")
        entries[group] = (f, denom)
    return entries, (n, joins, gathers)


def load_groups(paired):
    def generate():
        for item in records(paired / "program.train.jsonl"):
            if item["split"] != "train":
                raise ValueError("Nontraining record")
            yield json.loads(target_of(item))

    entries, sizes = candidates(generate())
    if sizes != (10000, 301662, 52278):
        raise ValueError(f"Training drift {sizes}")
    return entries


def probability(needs, rows, use_prior):
    mass = 0.0
    for idx, required in needs.items():
        entries, probs = rows[idx]
        weights = [entry[2] for entry in entries] if use_prior else probs
        matched = sum(
            w
            for (c, _, _), w in zip(entries, weights, strict=True)
            if all(c[t] == 5 + d for t, d in required)
        )
        if not matched:
            return 0.0
        mass += math.log(matched / sum(weights))
    return math.exp(mass / len(needs))


def propose(entries, locations, rows, emitted):
    offered = []
    hard = []
    ranks = {k: [] for k in ARMS if k != "panel"}
    for group, (n, available) in entries.items():
        if not all(e in locations for e in group):
            continue
        offered.append(group)
        needs = defaultdict(list)
        for e in group:
            idx, t, d = locations[e]
            needs[idx].append((t, d))
        score = (n + 1) / (available + 2)
        ranks["pairs"].append((-score, -n, group))
        if emitted.issuperset(group):
            ranks["hard"].append((-score, -n, group))
            hard.append(group)
        for k in ("soft", "prior"):
            w = probability(needs, rows, k == "prior")
            ranks[k].append((-score * w, -n, group))
    panels = defaultdict(list)
    for u, v in sorted(emitted):
        panels[u[0], v[0]].append((u, v))
    options = {k: [g for _, _, g in sorted(l)[:3]] for k, l in ranks.items()}
    options["panel"] = sorted(map(tuple, panels.values()), key=lambda g: (-len(g), g))[
        :3
    ]
    return {"choices": options, "dictionary": offered, "hard_dictionary": hard}


def predict(items, sig, s, bank, entries):
    q, h = items
    if q["input"][ask.HEIGHT] != sig[ask.HEIGHT]:
        raise ValueError("Changed input")
    plan = h["plans"]["height"]
    pred.reconstruct(s, bank, plan, q["rows"])
    _, seams = named(plan)
    locations = {}
    rows = {}
    emitted = set()
    for row in q["rows"]:
        i = row["idx"]
        rows[i] = (bank[i], row["probs"])
        label = bank[i][row["orig"]][0]
        for t, j in enumerate(row["slots"]):
            ends = seams[j][:2]
            for d in (0, 1):
                e = (ends[d], ends[1 - d])
                if e in locations:
                    raise ValueError("Duplicate address")
                locations[e] = (i, t, d)
                if label[t] == 5 + d:
                    emitted.add(e)
    if len(locations) != 2 * len(seams):
        raise ValueError("Incomplete assignment")
    return propose(entries, locations, rows, emitted)


def run(root, paired, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    if not (
        cfg["code"] == digest(Path(pred.__file__))
        and cfg["paired"] == digest(paired / "paired.json")
        and cfg["spec"] == digest(pred.SPEC)
        and digest(path) == pred.old.BANK
        and pred.old.config(paired)
        == read(root / pred.old.STUDY / "protocol.json")["training"]
    ):
        raise ValueError("Different inputs")
    model = read(path)
    s = pred.old.pred.decoder(model)
    entries = load_groups(paired)
    print(
        "unique groups",
        len(entries),
        "occurrences",
        sum(v[0] for v in entries.values()),
        flush=True,
    )
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "bank": digest(path),
        "paired": cfg["paired"],
        "archives": {
            pred.STUDY: ask.INPUT,
            ask.HEIGHT: pred.vocabulary.pred.pred.CONTROL,
        },
        "modules": [digest(Path(v.__file__)) for v in (pred, pred.store, ask)],
    }
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: predict(items, sig, s, model["bank"], entries),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

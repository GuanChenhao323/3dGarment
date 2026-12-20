"""Encode anonymous oriented panel neighborhoods and index source multiplicities."""

import argparse
import json
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import islice
from pathlib import Path

from audit_ordered_instructions import annotated
from audit_stitch_novelty import records
from fit_stitch_address_table import config
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from stitch_topology import structure

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

PLAN = Path("docs/panel-inventory.md")
LEVELS = ("sewn_order", "sewn_donor", "exact_order", "exact_donor")
MODES = (*LEVELS, *("named_" + k for k in LEVELS))


@lru_cache(50000)
def cycles(owner, seq):
    # A token is (external neighbor or None, loop separation, flip, role).
    if not seq:
        return ("[]", "[]", compact([owner, []]), compact([owner, []]))
    choices = [[], [], [], []]
    for i in range(len(seq)):
        ids = {}
        tmp = [[], [], [], []]
        for neighbor, local, flip, r in seq[i:] + seq[:i]:
            slot = 0 if neighbor is None else ids.setdefault(neighbor, len(ids) + 1)
            base = (slot, local, flip)
            literal = ("" if neighbor is None else neighbor, local, flip)
            tmp[0].append(base)
            tmp[1].append((*base, r))
            tmp[2].append(literal)
            tmp[3].append((*literal, r))
        for c, w in zip(choices, tmp, strict=True):
            c.append(w)
    return tuple(
        compact(min(x)) if i < 2 else compact([owner, min(x)])
        for i, x in enumerate(choices)
    )


def inventories(ann):
    sizes, links = ann
    result = {k: [] for k in MODES}
    for p, n in sizes.items():
        for resolution in ("sewn", "exact"):
            active = [
                (p, i) for i in range(n) if resolution == "exact" or (p, i) in links
            ]
            where = {a: i for i, a in enumerate(active)}
            seq = []
            for a in active:
                if a not in links:
                    seq.append((None, 0, -1, 0))
                    continue
                b, f, (kind, donor, _, _) = links[a]
                role = (
                    0
                    if kind == "seam_equal"
                    else (1 if kind == "ease" else 3) + int(donor)
                )
                if b[0] == p:
                    seq.append(
                        (None, (where[b] - where[a]) % len(active), int(f), role)
                    )
                else:
                    if not b[0]:
                        raise ValueError("Missing neighbor")
                    seq.append((b[0], 0, int(f), role))
            for j, tok in enumerate(cycles(p, tuple(seq))):
                name = (
                    ("named_" if j >= 2 else "")
                    + resolution
                    + ("_donor" if j % 2 else "_order")
                )
                result[name].append(tok)
    return result


class Library:
    def __init__(self, items):
        self.bags = [Counter(row) for row in items]
        self.index = defaultdict(int)
        self.exact = set()
        for i, c in enumerate(self.bags):
            self.exact.add(tuple(sorted(c.items())))
            for k, n in c.items():
                for j in range(1, n + 1):
                    self.index[k, j] |= 1 << i

    def cover(self, target):
        if not target:
            raise ValueError("No panels")
        rarity = {k: self.index.get((k, 1), 0) for k in target}
        missing = sum(n for k, n in target.items() if not rarity[k])
        output = {
            "missing": missing,
            "complete": int(not missing),
            "identical": 0,
            "one": 0,
            "two": 0,
            "witness": [],
        }
        if missing:
            return output
        output["identical"] = int(tuple(sorted(target.items())) in self.exact)

        def pool(counts):
            ids = (1 << len(self.bags)) - 1
            for pair in counts.items():
                ids &= self.index.get(pair, 0)
                if not ids:
                    break
            return ids

        def first(mask):
            return (mask & -mask).bit_length() - 1

        single = pool(target)
        if single:
            output.update(one=1, two=1, witness=[first(single)])
        else:
            mask = min(rarity.values(), key=int.bit_count)
            while mask:
                i = first(mask)
                mask &= mask - 1
                others = pool(target - self.bags[i]) & ~(1 << i)
                if others:
                    output.update(two=1, witness=[i, first(others)])
                    break
        if output["two"]:
            src = output["witness"]
            union = sum((self.bags[i] for i in src), Counter())
            if len(src) != len(set(src)) or not target <= union:
                raise ValueError("Invalid selected sources")
        if not output["identical"] <= output["one"] <= output["two"]:
            raise ValueError("Broken hierarchy")
        return output


def protocol(data):
    return {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "training": config(data),
        "plan": digest(PLAN),
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "fit_stitch_address_table",
                "stitch_topology",
                "audit_stitch_novelty",
            )
        ),
    }


def load(data, root, first=False):
    out = root / "panel_inventory"
    folder = out / ("first" if first else "all")
    info = read(folder / "done.json")
    if (
        read(out / "protocol.json") != protocol(data)
        or info["source"] != digest(out / "protocol.json")
        or info["library"] != digest(folder / "library.json")
        or info["n"] != (128 if first else 10000)
    ):
        raise ValueError("Changed panel inventory")
    return read(folder / "library.json")


def run(data, root, first):
    private(root)
    out = root / "panel_inventory"
    folder = out / ("first" if first else "all")
    folder.mkdir(parents=True, exist_ok=True)
    record_json(out / "protocol.json", protocol(data))
    earlier = None if first else load(data, root, True)
    n = 128 if first else 10000
    tokens = {k: {} for k in MODES}
    rows = {k: [] for k in MODES}
    ids = []
    for r in islice(records(data / "program.train.jsonl"), n):
        if r["split"] != "train":
            raise ValueError("Training inputs only")
        ids.append(r["design_id"])
        g = json.loads(target_of(r))
        bag = inventories(annotated(structure(g), ops=g["relations"]))
        for k, vals in bag.items():
            ids_k = tokens[k]
            rows[k].append(sorted(ids_k.setdefault(t, len(ids_k)) for t in vals))
    if len(set(ids)) != n:
        raise ValueError("Training coverage")
    if earlier and (
        ids[:128] != earlier["ids"]
        or any(
            rows[k][:128] != earlier["rows"][k]
            or any(tokens[k][s] != j for s, j in earlier["tokens"][k].items())
            for k in MODES
        )
    ):
        raise ValueError("Changed pilot inventory")
    record_json(folder / "library.json", {"tokens": tokens, "rows": rows, "ids": ids})
    info = {
        "source": digest(out / "protocol.json"),
        "n": n,
        "library": digest(folder / "library.json"),
        "panels": sum(map(len, rows[LEVELS[0]])),
        "sizes": {k: len(t) for k, t in tokens.items()},
    }
    record_json(folder / "done.json", info)
    print(info, digest(folder / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

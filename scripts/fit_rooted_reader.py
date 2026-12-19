"""Fit a five-role reader keyed by canonical directed sewing components."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

from audit_stitch_novelty import records
from fit_stitch_address_table import config, swap, vote
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from prepare_anonymous import declaration
from seam_fragments import signature

from sewable.gen.train import target_of

PLAN = Path("docs/rooted-stitch-program.md")
LEVELS = ("component", "panels", "words", "default")


class Sewing:
    def __init__(self, obj):
        self.size = {p["name"]: len(p["edges"]) for p in obj["panels"]}
        if len(self.size) != len(obj["panels"]) or min(self.size.values()) <= 0:
            raise ValueError("Invalid panel structure")
        self.mate = {}
        self.pairs = []
        for x, y, flag in obj["stitches"]:
            a, b = tuple(x), tuple(y)
            self.pairs.append((a, b))
            for u, v in ((a, b), (b, a)):
                if (
                    u in self.mate
                    or not 0 <= u[1] < self.size[u[0]]
                    or flag not in (0, 1)
                ):
                    raise ValueError("Invalid endpoint")
                self.mate[u] = (v, int(flag))

    def trace(self, start):
        # First discovery fixes each panel's canonical ID and edge zero.
        (other, _), flip = self.mate[start]
        focal = 1 if other == start[0] else 2
        queue = [start]
        seen = {start[0]: (0, start[1])}
        full = []
        local = []
        first_word = None
        for seq, (name, zero) in enumerate(queue):
            n = self.size[name]
            full.append(n)
            if seq < focal:
                local.append(n)
            word = []
            for j in range(n):
                entry = self.mate.get((name, (zero + j) % n))
                if not entry:
                    full.append(0)
                    if seq < focal:
                        local.append(0)
                    word.append(0)
                    continue
                word.append(1)
                (to, idx), rev = entry
                if to not in seen:
                    seen[to] = (len(queue), idx)
                    queue.append((to, idx))
                dest, origin = seen[to]
                offset = (idx - origin) % self.size[to]
                full.extend((1 + rev, dest, offset))
                if seq < focal:
                    local.extend(
                        (1 + rev, dest, offset if dest < focal else self.size[to])
                    )
            if seq == 0:
                first_word = tuple(word)
        return tuple(full), tuple(local), (first_word, flip, int(focal == 1))

    def signatures(self):
        for a, b in self.pairs:
            sides = zip(self.trace(a), self.trace(b), strict=True)
            keys = []
            for j, (u, v) in enumerate(sides):
                # At the coarsest level both endpoint words are needed.
                token = (min(u, v), max(u, v)) if j == 2 else min(u, v)
                fingerprint = hashlib.sha256(repr(token).encode("ascii")).hexdigest()
                keys.append((fingerprint, u > v, u == v))
            yield keys


def fit(items):
    pools = [defaultdict(list) for _ in range(3)]
    counts = [0] * 3
    n = 0
    for obj in items:
        for keys, code in zip(Sewing(obj).signatures(), obj["relations"], strict=True):
            cls, z, _ = declaration(code)
            for j, (key, reverse, tied) in enumerate(keys):
                if not tied:
                    pools[j][key].append((swap(cls) if reverse else cls, z))
                else:
                    counts[j] += 1
            n += 1
    return [{k: vote(v) for k, v in level.items()} for level in pools], counts, n


def decide(keys, bank, local=False):
    if not local and keys[0][2]:
        return 0, "default"
    for j in (2,) if local else (0, 1, 2):
        k, reverse, tie = keys[j]
        if tie or k not in bank[j]:
            continue
        cls, val = bank[j][k]
        if reverse:
            cls = swap(cls)
        code = 0 if cls == 0 else ["ease" if cls < 3 else "gather", (cls - 1) % 2, val]
        return code, LEVELS[j]
    return 0, "default"


def protocol(data):
    return {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "training": config(data),
        "helpers": signature(
            ("fit_stitch_address_table", "audit_stitch_novelty", "prepare_anonymous")
        ),
    }


def load(data, root, first=False):
    out = root / "rooted_reader"
    folder = out / ("first" if first else "all")
    info = read(folder / "done.json")
    if (
        read(out / "protocol.json") != protocol(data)
        or info["source"] != digest(out / "protocol.json")
        or info["tables"] != digest(folder / "lookup.json")
        or info["n"] != (128 if first else 10000)
        or (not first and info["seams"] != 301662)
    ):
        raise ValueError("Changed training bank")
    return read(folder / "lookup.json")


def run(data, root, first):
    private(root)
    out = root / "rooted_reader"
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", protocol(data))
    if not first:
        load(data, root, True)
    n = 128 if first else 10000

    def examples():
        count = 0
        for r in islice(records(data / "program.train.jsonl"), n):
            if r["split"] != "train":
                raise ValueError("Unexpected training split")
            count += 1
            yield json.loads(target_of(r))
        if count != n:
            raise ValueError("Short training file")

    tables, ties, total = fit(examples())
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    record_json(folder / "lookup.json", tables)
    info = {
        "source": digest(out / "protocol.json"),
        "tables": digest(folder / "lookup.json"),
        "n": n,
        "seams": total,
        "ties": ties,
        "sizes": list(map(len, tables)),
    }
    record_json(folder / "done.json", info)
    print(info, digest(folder / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

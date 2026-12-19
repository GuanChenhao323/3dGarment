"""Estimate directed amounts from role-matched training intervals and optional pre-solve lengths."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from fit_stitch_address_table import addresses, config, swap
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from seam_fragments import signature

from sewable.gen.train import target_of

PLAN = Path("docs/contour-conditioned-amounts.md")
TRAIN = "93d80ffbb0d6e70f1810ef5a8635fc8f828a1ef49442b606e014d9ec348db759"


def groups(address, kind, side):
    flip, keys, rev, tie = address
    if kind not in ("ease", "gather") or side not in (0, 1):
        raise ValueError("Unknown directed role")
    cls = (1 if kind == "ease" else 3) + (flip ^ side)
    for j, k in enumerate(keys):
        if j == 2 and tie:
            continue
        yield (j, k, swap(cls) if j == 2 and rev else cls)
    yield (3, "", kind)


def observations(obj):
    panels = {p["name"]: p for p in obj["panels"]}
    for spec, code, stitch in zip(
        addresses(obj), obj["relations"], obj["stitches"], strict=True
    ):
        if code == 0:
            continue
        kind, side, t = code
        edges = stitch[:2]
        d, r = [
            float(curve(panels[p], i).length())
            for p, i in (edges[side], edges[1 - side])
        ]
        if (
            min(d, r) < 0
            or not math.isfinite(d + r + t)
            or (kind == "gather" and t < 1.1)
            or (kind == "ease" and not 0 <= t <= 0.5)
        ):
            raise ValueError("Invalid interval")
        yield [spec, kind, side, t, d, r]


class Pool:
    def __init__(self, obs, kind):
        t, self.d, self.r = np.array(obs, dtype=float).T
        c = int(kind == "ease")
        span = np.divide(
            3 * (t + c), self.r, out=np.full_like(t, np.inf), where=self.r > 0
        )
        self.values = np.unique(t)
        self.tie = np.argsort(abs(self.values - np.median(t)), kind="stable")
        self.left = np.searchsorted(self.values, t - span, "left")
        self.right = np.searchsorted(self.values, t + span, "right")
        self.freq = self.best(np.ones_like(t))

    def best(self, w):
        n = len(self.values) + 1
        scores = np.cumsum(
            np.bincount(self.left, w, n) - np.bincount(self.right, w, n)
        )[:-1]
        # Account for round-off in weighted prefix sums.
        best = np.max(scores)
        return float(
            self.values[
                self.tie[np.argmax(scores[self.tie] >= best - 1e-12 * max(1.0, best))]
            ]
        )

    def choose(self, d, r):
        if min(d, r) < 0 or not math.isfinite(r + d):
            raise ValueError("Invalid query")
        log = -0.5 * (
            ((self.d - d) / (10 + 0.03 * d)) ** 2
            + ((self.r - r) / (10 + 0.03 * r)) ** 2
        )
        return self.freq, self.best(np.exp(log - log.max()))


class Bank:
    def __init__(self, rows):
        self.groups = defaultdict(list)
        self.cache = {}
        for spec, kind, side, t, d, r in rows:
            for g in groups(spec, kind, side):
                self.groups[g].append((t, d, r))

    def select(self, spec, kind, side, d, r):
        for g in groups(spec, kind, side):
            if g in self.groups:
                if g not in self.cache:
                    self.cache[g] = Pool(self.groups[g], kind)
                return g[0], self.cache[g].choose(d, r)
        raise ValueError("Missing type")


def protocol(data):
    src = config(data)
    if src["paired"] != TRAIN:
        raise ValueError("Wrong study")
    return {
        "source": src,
        "plan": digest(PLAN),
        "code": digest(Path(__file__)),
        "helpers": signature(
            ("fit_stitch_address_table", "probe_mate_length", "audit_stitch_novelty")
        ),
    }


def load_fit(out, first=False):
    path = out / "fit" / ("first" if first else "all")
    m = read(path / "done.json")
    metadata = out / "fit/protocol.json"
    cfg = read(metadata)
    if not (
        m["source"] == digest(metadata)
        and cfg["code"] == digest(Path(__file__))
        and cfg["plan"] == digest(PLAN)
        and cfg["source"]["paired"] == TRAIN
        and m["n"] == (128 if first else 10000)
        and m["hash"] == digest(path / "bank.json")
    ):
        raise ValueError("Changed training bank")
    rows = read(path / "bank.json")
    if len(rows) != m["directed"]:
        raise ValueError("Incomplete training bank")
    return Bank(rows)


def run(data, out, first):
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private artifacts")
    path = out / "fit" / ("first" if first else "all")
    path.mkdir(parents=True, exist_ok=True)
    meta = out / "fit/protocol.json"
    record_json(meta, protocol(data))
    if not first:
        load_fit(out, True)
    n = 128 if first else 10000
    rows = []
    count = seams = 0
    for row in records(data / "program.train.jsonl"):
        if first and count == n:
            break
        if row["split"] != "train":
            raise ValueError("Not training")
        obj = json.loads(target_of(row))
        count += 1
        seams += len(obj["stitches"])
        rows.extend(observations(obj))
    if count != n or (not first and seams != 301662):
        raise ValueError("Wrong training cohort")
    record_json(path / "bank.json", rows)
    record_json(
        path / "done.json",
        {
            "source": digest(meta),
            "n": n,
            "seams": seams,
            "directed": len(rows),
            "hash": digest(path / "bank.json"),
        },
    )
    b = load_fit(out, first)
    print(n, seams, len(rows), len(b.groups), digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

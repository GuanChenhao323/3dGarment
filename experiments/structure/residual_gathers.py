"""Fit grouped gather ratios using the joint leave-one-out error of an image regressor."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from audit_realized_graphs import named
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from scipy.linalg import cho_factor, cho_solve

from experiments.structure import visual_seam_votes as reader
from sewable.gen.stitch_program import compact

base = reader.base
STUDY = "residual_gathers"
SPEC = Path("docs/residual-gathers.md")
METHODS = ("center", "marginal", "joint", "shift", "frequency")


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": reader.protocol(features, paired),
    }


def groups(stitches, ops):
    result = defaultdict(list)
    for j, (link, c) in enumerate(zip(stitches, ops, strict=True)):
        if c and c[0] == "gather":
            result[link[c[1]][0], link[1 - c[1]][0]].append(j)
    return dict(result)


def training(paired, n):
    bank = defaultdict(dict)
    for i, _, g in base.rows(paired, "program", 0, n):
        panels = {p["name"]: p for p in g["panels"]}
        st, ops = g["stitches"], g["relations"]
        for key, idx in groups(st, ops).items():
            values = {ops[j][2] for j in idx}
            if len(values) != 1:
                raise ValueError("Inconsistent gather ratio")
            length = max(
                float(curve(panels[key[1]], st[j][1 - ops[j][1]][1]).length())
                for j in idx
            )
            t = values.pop()
            if not (1.1 <= t <= 3 and 0 < length < float("inf")):
                raise ValueError("Invalid training gather")
            bank[key][i - 1] = (t, length)
    if n == 10000 and sum(map(len, bank.values())) != 46664:
        raise ValueError("Incomplete pair support")
    return bank


def fit(kernel, cross, targets):
    # The intercept is not regularized. This is the training block of
    # the inverse augmented system [K + ridge I, 1; 1^T, 0].
    n = len(targets)
    a = kernel.copy()
    a.flat[:: n + 1] += 0.05
    inv = cho_solve(cho_factor(a, overwrite_a=True), np.eye(n))
    u = inv.sum(1)
    intercept = (u @ targets) / u.sum()
    alpha = inv @ (targets - intercept)
    diagonal = inv.diagonal() - u * u / u.sum()
    if not np.all(diagonal > 0):
        raise ValueError("Degenerate PRESS diagonal")
    return cross.T @ alpha + intercept, alpha / diagonal[:, None]


def select(center, scenarios, lengths):
    idx = np.linspace(0, len(scenarios) - 1, min(128, len(scenarios)), dtype=int)
    menu = np.round(
        np.vstack(
            [
                center,
                np.median(scenarios, axis=0),
                np.full_like(center, 1.1),
                scenarios[idx],
            ]
        ),
        3,
    )
    accepted = np.ones((len(menu), len(scenarios)), dtype=bool)
    marginal = menu[0].copy()
    common = np.ones(len(scenarios), dtype=bool)
    for j in range(len(center)):
        ratios = scenarios[:, j]
        hit = np.abs(menu[:, j, None] - ratios) * lengths[:, j] <= 3 * ratios
        best = hit.sum(1).argmax()
        marginal[j] = menu[best, j]
        common &= hit[best]
        accepted &= hit
    score = accepted.sum(1)
    j = score.argmax()
    joint = menu[j] if score[j] > common.sum() else marginal
    return menu[0], marginal, joint


def proposals(bank, keys, images, k, n):
    ids = (
        sorted(set.intersection(*(set(bank.get(key, {})) for key in keys)))
        if keys
        else []
    )
    if len(ids) < 16:
        return len(ids), {}
    train, length = np.array([[bank[key][j] for key in keys] for j in ids]).transpose(
        2, 0, 1
    )
    y = np.log(train)
    nq = len(k) - n
    q = np.array(images)
    test = np.r_[q, (q + 1) % nq] + n
    mu, errors = fit(k[np.ix_(ids, ids)], k[np.ix_(ids, test)], y)
    lo, hi = y.min(0), y.max(0)
    freq = select(np.exp(y.mean(0)), train, length)[2]

    def readout(m):
        point = np.exp(np.clip(m, lo, hi))
        population = np.exp(np.clip(m + errors, lo, hi))
        return select(point, population, length)

    out = {}
    for j, i in enumerate(images):
        center, marginal, joint = readout(mu[j])
        shift = readout(mu[j + len(q)])[2]
        out[i] = dict(zip(METHODS, [center, marginal, joint, shift, freq], strict=True))
    return len(ids), out


def replace(ops, group, keys, amounts):
    codes = list(ops)
    for key, t in zip(keys, amounts, strict=True):
        for j in group[key]:
            if codes[j][0] != "gather" or not 1.1 <= t <= 3:
                raise ValueError("Changed non-gather or out of range")
            codes[j] = [*ops[j][:2], float(t)]
    return codes


def predict(src, bank, k, n, ids):
    asks = defaultdict(list)
    cases = {}
    for i in ids:
        plan = checked(*src, i)["plans"]["coupled"]["partners"]
        codes = plan["operations"]
        group = groups(named(plan)[1], codes)
        asks[tuple(sorted(group))].append(i - 1)
        cases[i - 1] = codes, group
    results = {}
    for keys, images in sorted(asks.items()):
        count, values = proposals(bank, keys, images, k, n)
        for i in images:
            codes, group = cases[i]
            output = {
                m: replace(codes, group, keys, values[i][m]) if values else codes
                for m in METHODS
            }
            results[i + 1] = {
                "rank": i + 1,
                "input": src[1][f"case_{i + 1:03d}.json"],
                "pairs": len(keys),
                "support": count,
                "codes": output,
            }
    return results


def run(features, root, paired, tower, cells, first, published):
    private(root)
    if first and published:
        raise ValueError("Full replay only")
    src = reader.inputs(root, paired)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if first:
        training(paired, 128)
        reader.image.kernel(features, tower, cells, 128)
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    bank = training(paired, 10000)
    k = reader.image.kernel(features, tower, cells, 10000)
    if k.shape != (10500, 10500):
        raise ValueError("Missing images")
    answers = predict(src, bank, k, 10000, ids)
    files = {}
    for i in ids:
        f = out / f"case_{i:03d}.json"
        obj = json.loads(
            compact({**answers[i], "source": digest(out / "protocol.json")})
        )
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
    if not published:
        finish(out, part, files)
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(key, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

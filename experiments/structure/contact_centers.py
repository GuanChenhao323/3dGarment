"""Audit fixed role substitutions and intact center coverage at one correspondence."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from audit_seam_menus import maps
from paired8_transfer import load_sources, reference
from predict_stitch_program import digest, read
from score_rule_recovery import expected

from experiments.structure import grade_contact_numbers as grade

SPEC = Path("docs/contact-centers.md")
STUDY = "contact_centers"
PRED = "be3851a3b59b53415cf9f25b015b7c76c0afa1e09fe10d06205b900c11b13867"
GRADE = "6c061506d8f92ba71b789b04324871588c7ec7d2b92744f5d4072d669ee621bd"
draw = grade.draw
ordered = grade.ordered
model = draw.train.model
KEYS = (
    "direction",
    "original",
    "joint",
    "ease",
    "gather",
    "switch",
    "menu",
    "scalar",
    "union",
)
SOURCES = (*draw.SOURCES, *draw.BASES)


@torch.no_grad()
def options(data, ops, selected, reader, image):
    pos, x, g = model.inputs(data, ops)
    values = {i: [op[2]] * model.K for i, op in enumerate(ops) if op}
    if pos:
        net, mean, sd = reader
        x = model.normalize(x, mean, sd)
        vals = net(x, image[None], g, torch.zeros_like(g))
        chosen = model.choose(*vals, x[:, -1], g, True)
        membership = {}
        for i, mu, y, t in zip(
            pos, vals[1].tolist(), chosen.tolist(), g.tolist(), strict=True
        ):
            a, b, _ = data[1][i]
            contact = frozenset((a[0], b[0]))
            if (
                membership.setdefault(contact, t) != t
                or selected[i] != [*ops[i][:2], y]
                or y not in mu
            ):
                raise ValueError("Different numerical proposal")
            values[i] = mu
        if len(set(membership.values())) != len(membership):
            raise ValueError("Aliased contacts")
    out = []
    for i, ((a, b, _), orig, pred) in enumerate(
        zip(data[1], ops, selected, strict=True)
    ):
        if i not in pos and orig != pred:
            raise ValueError("Changed fixed code")
        if not orig:
            continue
        v = [
            orig[2],
            pred[2],
            pred[2] if orig[0] == "ease" else orig[2],
            pred[2] if orig[0] == "gather" else orig[2],
            *values[i],
        ]
        out.append((a, b, (orig[0], orig[1] == 0), np.array(v)))
    return out


def feasible(rows, truth):
    summary = np.ones(len(KEYS), bool)
    joint = {}
    for a, b, role, values in rows:
        if a not in truth:
            continue
        kind, donor, r, L = truth[a]
        if (kind, donor) != role:
            return np.zeros_like(summary)
        tests = np.abs(values - r) * L / (r + int(kind == "ease")) <= 3
        key = frozenset((a[0], b[0]))
        joint.setdefault(key, np.ones(len(values), bool))[:] &= tests
        summary[7] &= tests[4:].any()
    for t in joint.values():
        summary[1:5] &= t[:4]
        summary[5] &= t[:2].any()
        summary[6] &= t[4:].any()
        summary[8] &= t[0] or t[4:].any()
    return summary


def planned(data, ops, rows, targets):
    parts = ordered.rings(ordered.annotated(data, ops=ops), True)
    mat = np.zeros((len(parts), len(targets), len(KEYS)), bool)
    for i, a in enumerate(parts):
        for j, b in enumerate(targets):
            for m in maps(a, b):
                if any(
                    a[x][3] and ordered.quality(a[x][3], b[y][3]) < 3
                    for x, y in m.items()
                ):
                    continue
                mat[i, j] |= feasible(rows, {x: b[y][3] for x, y in m.items()})
    return [int(ordered.bottleneck(p.astype(int)) > 0) for p in mat.transpose(2, 0, 1)]


def fixed_trace(data, links, labels):
    truth = {}
    for (a, _, _), link in zip(data[1], links, strict=True):
        if link["source"] != "gt_match":
            raise ValueError("No match on directed success")
        ga, gb = link["gt"]
        k, side, r, L = labels[draw.pair(ga, gb)]
        truth[a] = (k, tuple(ga) == side, r, L)
    return truth


def audit(i, items, sig, cohort, source, texts, pop, reader, image):
    d, grades, h = items
    _, proof, hashes = source(i)
    if not (
        i == d["rank"] == grades["rank"] == h["rank"]
        and grades["input"][draw.STUDY] == sig[draw.STUDY]
        and d["input"][draw.HEIGHT] == sig[draw.HEIGHT]
        and d["input8"] == hashes["draw8"]
    ):
        raise ValueError("Different source")
    results = {k: grades[k] for k in ("unseen", "novel", "group")}
    ref = cohort[i - 1]
    labels = expected(*reference(pop[i - 1]))
    target = ordered.annotated(
        ordered.structure(json.loads(ref["geometry_text"])),
        truth=ordered.expected(*ordered.reference(ref)),
    )
    targets = ordered.rings(target, True)
    for src in SOURCES:
        plan = src in draw.SOURCES
        status = grades[src]
        side = status["original"]["side" if plan else "full_side"]
        if not side:
            flags = [0] * len(KEYS)
        elif plan:
            ops = d["plans"][src]
            data = ordered.named(h["plans"]["height"])
            rows = options(data, ops["original"], ops["joint"], reader, image)
            flags = planned(data, ops["original"], rows, targets)
        else:
            ops = d["drawings"][src]
            obj = json.loads(texts[src][i - 1])
            data, orig = draw.unpack(obj, ops["original"])
            _, chosen = draw.unpack(obj, ops["joint"])
            rows = options(data, orig, chosen, reader, image)
            truth = fixed_trace(data, proof["proof"][src]["initial"], labels)
            flags = feasible(rows, truth).astype(int).tolist()
        k = "signed" if plan else "full_rule"
        if flags[:3] != [side, status["original"][k], status["joint"][k]]:
            raise ValueError("Baseline mismatch")
        if not (
            flags[2] <= flags[6] <= flags[7]
            and max(flags[1:3]) <= flags[5] <= flags[8]
            and flags[6] <= flags[8]
        ):
            raise ValueError("Non-nested support")
        results[src] = dict(zip(KEYS, flags, strict=True))
    return results


def attribution(rows):
    result = Counter()
    for r in rows:
        if r["original"] == r["joint"]:
            continue
        k = "gain" if r["joint"] else "loss"
        e = r["ease"] == r["joint"]
        g = r["gather"] == r["joint"]
        result[k] += 1
        result[
            k
            + "_"
            + ("either" if e and g else "ease" if e else "gather" if g else "combined")
        ] += 1
        if k == "loss" and not r["menu"]:
            result["outside"] += 1
    return {
        k: result[k]
        for k in (
            "outside",
            *[
                k + j
                for k in ("gain", "loss")
                for j in ("", "_ease", "_gather", "_either", "_combined")
            ],
        )
    }


def tables(rows):
    out = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        for src in SOURCES:
            s = [r[src] for r in rows if group == "all" or r[group]]
            if len(s) != n:
                raise ValueError("Wrong group")
            out.append(
                {
                    "group": group,
                    "source": src,
                    "n": n,
                    **{k: sum(v[k] for v in s) for k in KEYS},
                    **attribution(s),
                }
            )
    return {"contact_centers_scores.csv": out}


def run(root, paired, refs, features, tower, cells, val, adr, full, published):
    torch.set_num_threads(1)
    cfg = read(root / draw.STUDY / "protocol.json")
    prev = read(root / grade.STUDY / "protocol.json")
    inputs, source, _, _, texts, pop = load_sources(val, adr, refs)
    if not (
        cfg["code"] == digest(Path(draw.__file__))
        and prev["code"] == digest(Path(grade.__file__))
        and prev["inputs"] == inputs
        and prev["refs"] == digest(refs)
        and cfg["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Changed archives")
    cohort = ordered.cohort(paired, refs)
    reader = draw.train.restore(root, cfg["fit"])["joint"]
    images = draw.train.images(root, features, tower, cells, 10000, True)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": digest(root / grade.STUDY / "protocol.json"),
        "archives": {
            draw.STUDY: PRED,
            grade.STUDY: GRADE,
            draw.HEIGHT: cfg["archives"][draw.HEIGHT],
        },
    }
    if full:
        draw.store.old.base.check(root / STUDY, "first")
    draw.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: audit(
            i, items, sig, cohort, source, texts, pop, reader, images[i - 1]
        ),
        tables,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "features", "tower", "cells", "val", "adr"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))

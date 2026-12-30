"""Paired corrections of zero versus nonzero free runs on predicted training plans."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import FREE, LIMIT
from check_plan_evidence import render
from predict_stitch_program import digest, read, record_json

from experiments.structure import chord_context as local

audit = local.audit
trainer = local.trainer
support = local.support
STUDY = "free_gap_intervention"
ARMS = ("original", "presence", "count", "both")


def edit(panel, target, arm):
    ports = [i for i, t in enumerate(panel) if t != FREE]
    old = local.free_counts(len(panel), ports)
    changed = {}
    gaps = {}
    for i, n in old.items():
        if n != target[i]:
            changed[i] = "count" if min(n, target[i]) > 0 else "presence"
        gaps[i] = target[i] if n != target[i] and arm in (changed.get(i), "both") else n
    label = (
        "mixed"
        if len(set(changed.values())) > 1
        else next(iter(changed.values()), "same")
    )
    lead = min(ports[0], gaps[ports[-1]])
    new = [FREE] * lead
    for i in ports:
        new.append(panel[i])
        new.extend([FREE] * (gaps[i] - (lead if i == ports[-1] else 0)))
    if len(new) < 3:
        return panel, 1, label
    return new, 0, label


def transform(tokens, truth, mapping, arm):
    src, pairs = support.shape(tokens)
    dst, _ = support.shape(truth)
    start = 0
    out = []
    labels = []
    fallback = 0
    for k, n in src.items():
        m = {i: r for (p, i), r in mapping.items() if p == k}
        (name,) = {v[0] for v in m.values()}
        right = local.free_counts(dst[name], [i for _, i in m.values()])
        target = {i: right[t] for i, (_, t) in m.items()}
        panel, skip, label = edit(tokens[start : start + n], target, arm)
        out.extend([*panel, tokens[start + n]])
        start += n + 1
        labels.append(label)
        fallback += skip
    overflow = int(len(out) > LIMIT)
    if overflow:
        out = tokens
    if arm == "original" and tokens != out:
        raise ValueError("Changed original")
    if [i for i in tokens if i != FREE] != [i for i in out if i != FREE]:
        raise ValueError("Non-free action changed")
    sizes, after = support.shape(out)

    def order(names, links):
        index = {
            p: {
                t: i
                for i, t in enumerate(
                    sorted(u for a, b, _ in links for q, u in (a, b) if q == p)
                )
            }
            for p in names
        }
        return [(p, index[p][i], q, index[q][j], f) for (p, i), (q, j), f in links]

    if order(src, pairs) != order(sizes, after):
        raise ValueError("Pairing changed")
    return out, fallback, overflow, labels


def measure(row, tokens, sample, coords, program, args):
    pred = row["actions"]
    mapping = {tuple(a): tuple(b) for a, b in row["targets"]}
    idx, nxt, *_ = trainer.vec.links(tokens)
    aa = idx[:, :2].flatten()
    xy = 120 * coords[:, :2].sinh()
    chords = (xy[nxt[aa]] - xy[aa]).double()
    rule, order = trainer.transport(
        trainer.rows(pred)[0], trainer.rows(tokens)[0], mapping, program[idx[:, 2]]
    )
    net, img, cls, layer = args
    result = {
        "rank": row["rank"],
        "ports": len(order),
        "teacher": float(sample["teacher"][1].norm(dim=1).sum()),
    }
    cache = {}
    for arm in ARMS:
        stream, skip, over, labels = transform(pred, tokens, mapping, arm)
        key = tuple(stream)
        if key not in cache:
            _, d, edges, *_ = trainer.context(net, img, cls, stream, rule, layer)
            err = chords - d[edges[order, 0]].double()
            if arm == "original" and not torch.equal(err, sample["exposed"][1]):
                raise ValueError("Replay drift")
            if not torch.isfinite(err).all():
                raise ValueError("Nonfinite residual")
            cache[key] = float(err.norm(dim=1).sum())
        result[arm] = cache[key]
        result[arm + "_small"] = skip
        result[arm + "_long"] = over
        result[arm + "_edited"] = int(stream != pred)
        for name in ("same", "presence", "count", "mixed"):
            result[name + "_panels"] = labels.count(name)
    return result


def effects(a, p, c, b):
    return (a - p + c - b) / 2, (a - c + p - b) / 2


def tables(items):
    def total(k):
        return sum(r[k] for r in items)

    n = total("ports")
    stats = []
    for arm in ARMS:
        stats.append(
            {
                "arm": arm,
                "n": len(items),
                "ports": n,
                "mean_um": round(1000 * total(arm) / n),
                "helped": sum(r[arm] < r["original"] - 1e-7 for r in items),
                "hurt": sum(r[arm] > r["original"] + 1e-7 for r in items),
                "fallback": total(arm + "_small"),
                "overflow": total(arm + "_long"),
                "edited": total(arm + "_edited"),
            }
        )
    a, p, c, b = [total(k) for k in ARMS]
    x, y = effects(a, p, c, b)
    gap = a - total("teacher")
    good = (
        a > b
        and 2 * (a - b) >= gap
        and stats[-1]["helped"] > stats[-1]["hurt"]
        and not any(r["overflow"] for r in stats)
    )
    choice = (
        (
            "presence"
            if 3 * x >= 2 * (a - b)
            else "count"
            if 3 * y >= 2 * (a - b)
            else "stop"
        )
        if good
        else "stop"
    )
    gate = {k: total(k + "_panels") for k in ("same", "presence", "count", "mixed")}
    gate.update(
        {
            k: round(1000 * v / n)
            for k, v in (
                ("presence_um", x),
                ("count_um", y),
                ("gap_um", gap),
                ("left_um", b - total("teacher")),
            )
        }
    )
    gate["choice"] = choice
    return {"gap_edit": stats, "gap_edit_gate": [gate]}


@torch.no_grad()
def run(features, data, serial, plain, relations, prior, root, receipt, published):
    samples, _, ranks, _ = audit.replay(
        features, data, serial, plain, relations, prior, root, receipt
    )
    plans = read(root / support.STUDY / "all/plans.json")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        ids = f["offsets"]
        seq = f["steps"][:, 0]
        xy = torch.from_numpy(f["values"])
    program = torch.from_numpy(np.load(data / "program.npy", allow_pickle=False))
    net, x, cfg = trainer.vec.backbone(features, data, serial, plain, "train")
    cls = trainer.vec.classifiers(relations, plain, cfg)
    layer = trainer.draw.train.load(root, prior)["coupled"]
    items = []
    for rank, sample in zip(ranks, samples, strict=True):
        tokens = seq[ids[rank - 1] : ids[rank]].tolist()
        s = slice(ids[rank - 1], ids[rank])
        items.append(
            measure(
                plans[rank - 1],
                tokens,
                sample,
                xy[s],
                program[s],
                (net, x[rank - 1 : rank], cls, layer),
            )
        )
    if sum(t["ports"] for t in items) != 7444:
        raise ValueError("Lost port")
    reports = tables(items)
    d = root / STUDY / "all"
    if not published:
        d.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, buf in [
        ("panels.csv", render(items)),
        *((k + ".csv", render(v)) for k, v in reports.items()),
    ]:
        f = d / name
        if not published and not f.exists():
            f.write_bytes(buf)
        if f.read_bytes() != buf or (
            published
            and name != "panels.csv"
            and Path("reports", name).read_bytes() != buf
        ):
            raise ValueError("Table drift")
        files[name] = digest(f)
    info = {
        "fit": receipt,
        "files": files,
        "code": [
            digest(Path(p))
            for p in (
                __file__,
                audit.__file__,
                local.__file__,
                "docs/free-gap-intervention.md",
            )
        ],
    }
    f = d / "done.json"
    if not published and not f.exists():
        record_json(f, info)
    if read(f) != info:
        raise ValueError("Receipt drift")
    print(digest(f), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "prior", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

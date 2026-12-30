"""Re-encode equivalent cyclic origins and check the frozen chord predictions."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from check_plan_evidence import render
from predict_stitch_program import digest, read, record_json

from experiments.structure import free_gap_intervention as gap

local = gap.local
audit = local.audit
trainer = local.trainer
support = local.support
STUDY = "chord_origin"
ARMS = ("original", "counts", "origin", "both", "teacher")


def encode(sizes, links):
    slots = {(p, i): j for j, (a, b, _) in enumerate(links) for p, i in (a, b)}
    live = []
    result = []
    for name, n in sizes.items():
        for i in range(n):
            key = name, i
            j = slots.get(key)
            if j is None:
                result.append(FREE)
            elif j not in live:
                _a, b, f = links[j]
                result.append(OPEN + 2 * int(key == b) + int(f))
                live.append(j)
            else:
                result.append(CLOSE + len(live) - 1 - live.index(j))
                live.remove(j)
        result.append(NEXT)
    result[-1] = END
    panels, pairs = support.shape(result)
    if panels != sizes or sorted(pairs) != sorted(links):
        raise ValueError("Re-encoding changed directed stitch")
    return result


def rotate(stream, mapping):
    sizes, links = support.shape(stream)
    if encode(sizes, links) != stream:
        raise ValueError("Noncanonical pointer encoding")
    shift = {}
    for name, n in sizes.items():
        ids = {i: j for (p, i), (q, j) in mapping.items() if p == name}
        first = min(ids, key=ids.get)
        lead = 0
        while lead < ids[first] and (first - lead - 1) % n not in ids:
            lead += 1
        shift[name] = (first - lead) % n

    def move(port):
        p, i = port
        return p, (i - shift[p]) % sizes[p]

    out = encode(sizes, [(move(a), move(b), f) for a, b, f in links])
    return (
        out,
        {move(k): v for k, v in mapping.items()},
        sum(v != 0 for v in shift.values()),
    )


def measure(row, tokens, sample, coords, program, args):
    pred = row["actions"]
    mapping = {tuple(a): tuple(b) for a, b in row["targets"]}
    idx, nxt, *_ = trainer.vec.links(tokens)
    aa = idx[:, :2].flatten()
    xy = 120 * coords[:, :2].sinh()
    chords = (xy[nxt[aa]] - xy[aa]).double()
    net, img, cls, layer = args
    result = {
        "rank": row["rank"],
        "ports": len(aa),
        "teacher": float(sample["teacher"][1].norm(dim=1).sum()),
    }
    fixed, skip, over, _ = gap.transform(pred, tokens, mapping, "both")
    if skip or over:
        raise ValueError("S378 fallback")
    fixedmap = {
        v: mapping[u]
        for u, v in zip(trainer.rows(pred)[0], trainer.rows(fixed)[0], strict=True)
    }
    for arm, base, ref in (
        ("original", pred, mapping),
        ("counts", fixed, fixedmap),
        ("origin", pred, mapping),
        ("both", fixed, fixedmap),
    ):
        seq, m, shifts = (
            rotate(base, ref) if arm in ("origin", "both") else (base, ref, 0)
        )
        if arm == "both":
            result["exact"] = int(seq == tokens)
        rule, order = trainer.transport(
            trainer.rows(seq)[0], trainer.rows(tokens)[0], m, program[idx[:, 2]]
        )
        if arm == "original":
            original = rule[order[::2] // 2]
        if not torch.equal(rule[order[::2] // 2], original):
            raise ValueError("Command drift")
        _, d, edges, *_ = trainer.context(net, img, cls, seq, rule, layer)
        err = chords - d[edges[order, 0]].double()
        if arm == "original" and not torch.equal(err, sample["exposed"][1]):
            raise ValueError("Original drift")
        if seq == tokens and not torch.equal(err, sample["teacher"][1]):
            raise ValueError("Teacher drift")
        if not torch.isfinite(err).all():
            raise ValueError("Nonfinite residual")
        result[arm] = float(err.norm(dim=1).sum())
        result[arm + "_shifts"] = shifts
    return result


def tables(items):
    n = sum(r["ports"] for r in items)
    t = []
    for k in ARMS:
        t.append(
            {
                "arm": k,
                "n": len(items),
                "ports": n,
                "mean_um": round(1000 * sum(r[k] for r in items) / n),
                "garment_um": round(1000 * np.mean([r[k] / r["ports"] for r in items])),
                "helped": sum(r[k] < r["original"] - 1e-7 for r in items),
                "hurt": sum(r[k] > r["original"] + 1e-7 for r in items),
                "panels_shifted": sum(r.get(k + "_shifts", 0) for r in items),
            }
        )
    a, c, o, b, y = [sum(r[k] for r in items) for k in ARMS]
    dc, do = gap.effects(a, c, o, b)
    good = (
        2 * (a - o) >= a - y
        and sum((r["origin"] - r["original"]) / r["ports"] for r in items) < 0
        and t[2]["helped"] > t[2]["hurt"]
    )
    gate = {
        "exact": sum(r["exact"] for r in items),
        "counts_um": round(1000 * dc / n),
        "origin_um": round(1000 * do / n),
        "advance": int(good),
    }
    return {"origin_chords": t, "origin_chord_gate": [gate]}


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
    d = root / gap.STUDY / "all"
    if (
        digest(d / "done.json")
        != "7d5d19b93a698d34bfff663f32ba7d2a7ddbc71763666d9f5edd5062c3efe532"
        or digest(d / "panels.csv") != read(d / "done.json")["files"]["panels.csv"]
    ):
        raise ValueError("Changed S378")
    with (d / "panels.csv").open(encoding="ascii") as f:
        for a, b in zip(items, csv.DictReader(f), strict=True):
            if (
                a["rank"] != int(b["rank"])
                or a["original"] != float(b["original"])
                or a["counts"] != float(b["both"])
            ):
                raise ValueError("S378 mismatch")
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
                gap.__file__,
                "docs/chord-origin.md",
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

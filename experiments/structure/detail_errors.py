"""Training-only study of out-of-sample gather errors and image detail."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pool_fold_bands as bands
import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from paired_endpoint import locked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json

from experiments.structure import predict_deleted_gathers as prev
from experiments.structure import spatial_contact_images as vis
from experiments.structure.deleted_gathers import Smooth

STUDY = prev.model.STUDY + "/detail_errors"
SPEC = Path("docs/detail-errors.md")
ARCHIVE = "e72589d9aff5143442cdf69a1125eb79d87a10e0fd28212732e07b0d5985973f"
ARMS = ("median", "base", "repeat", "coarse", "detail", "shift")


def held(design):
    return int.from_bytes(hashlib.sha256(str(design).encode()).digest(), "big") % 5 == 0


def standard(x, fit):
    v = x.astype(float)
    a = v[fit]
    return ((v - a.mean(0)) / a.std(0).clip(0.01)).clip(-5, 5)


def pool(x):
    if x.shape[1:] != (9, 32, 32) or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("Expected nonnegative derivative archive")
    v = x.reshape(len(x), 9, 8, 4, 8, 4).mean((3, 5), dtype=float)
    delta = np.diff(np.log(0.01 + v[:, 1:].reshape(len(x), 4, 2, 8, 8)), axis=1)

    def order(a):
        return a.reshape(len(x), -1, 8, 8).transpose(0, 2, 3, 1).reshape(len(x), -1)

    return order(v[:, :3]), order(delta)


def images(features, tower, cells, folder, fit):
    n = len(fit)
    m = locked(features / "done.json", vis.x.FEATURES)
    project = locked(features / "protocol.json", m["source"])
    frozen = locked(tower / "done.json", vis.TOWER)
    origin = locked(tower / "protocol.json", frozen["source"])
    raw = locked(cells / "protocol.json", vis.CELLS)
    locked(folder / "done.json", ARCHIVE)
    z = bands.load(folder, "train", n == 128, vis.x.PAIRING)
    refs = read(folder / "protocol.json")["renders"]
    if (
        project["source"] != vis.TOWER
        or origin["source"] != vis.CELLS
        or raw["paired"] != vis.x.PAIRING
        or len(z) != n
    ):
        raise ValueError("Source mismatch")
    grids = []
    for i, f in vis.parts(cells, "train", n):
        r = locked((features / f.name).with_suffix(".json"), m["files"][f.name])
        if not refs[f.name] == r["renders"] == read(f.with_suffix(".json"))["renders"]:
            raise ValueError("Changed render order")
        grids.append(vis.validate(f, min(128, n - i)))
    vectors = vis.regions(tower, features, "train", n).reshape(n, -1)
    return tuple(standard(v, fit) for v in (np.concatenate(grids), vectors, *pool(z)))


def observations(paired, n):
    ids = []
    examples = defaultdict(list)
    for i, name, g in prev.model.base.rows(paired, "program", 0, n):
        ids.append(name)
        panels = {p["name"]: p for p in g["panels"]}
        seen = set()
        for key, j, rev in prev.src.ordered(g["stitches"]):
            op = g["relations"][j]
            c = prev.model.image.role(op, rev)
            if c < 3:
                continue
            p, r = g["stitches"][j][1 - op[1]]
            length = float(prev.src.curve(panels[p], r).length())
            if key in seen or not 0 <= length < np.inf or not 1.1 <= op[2] <= 3:
                raise ValueError("Invalid training gather")
            seen.add(key)
            examples[key, c].append((i - 1, op[2], length))
    if len(set(ids)) != n or (
        n == 10000 and (len(examples), sum(map(len, examples.values()))) != (272, 55096)
    ):
        raise ValueError("Training drift")
    return ids, examples


def kernel(x, idx, n):
    return vis.x.kernel(x[idx], n)


def predict(data, a, b, shift, t):
    if len(set(a)) != len(a) or set(a) & (set(b) | set(shift)) or len(b) != len(shift):
        raise ValueError("Invalid split")
    u, v, coarse, detail = data
    ab = np.r_[a, b]
    n = len(a)
    k = (kernel(u, ab, 6) + kernel(v, ab, 4)) / 2
    base = Smooth(k[:n, :n], t)

    def query(model, k):
        w = k[n:, :n] @ model.p + model.bias
        return w @ model.y

    y = query(base, k)

    def correct(z):
        model = Smooth(z[:n, :n], np.exp(base.deleted))
        return query(model, z)

    extra = correct(kernel(detail, np.r_[ab, shift], 4))
    out = np.column_stack(
        (
            np.full(len(b), np.log(np.median(t))),
            y,
            y + 0.5 * correct(k),
            y + 0.5 * correct(kernel(coarse, ab, 4)),
            y + 0.5 * extra[: len(b)],
            y + 0.5 * extra[len(b) :],
        )
    )
    if not np.isfinite(out).all():
        raise ValueError("Invalid log prediction")
    return np.exp(out).clip(1.1, 3)


def evaluate(ids, examples, data, fit, minimum):
    test = np.flatnonzero(~fit)
    shift = dict(zip(test, np.roll(test, -(len(test) // 2)), strict=True))
    rows = {
        int(i): {"rank": int(i) + 1, "design": ids[i], "total": 0, "observations": []}
        for i in test
    }
    active = 0
    for (addr, c), obs in sorted(examples.items()):
        idx = np.array([i for i, _, _ in obs])
        train = fit[idx]
        a, b = idx[train], idx[~train]
        for i in b:
            rows[i]["total"] += 1
        t = np.array([val for _, val, _ in obs])[train]
        if len(a) < minimum or len(set(t)) < 2 or not len(b):
            continue
        active += 1
        pred = predict(data, a, b, [shift[i] for i in b], t)
        for (i, val, length), y in zip(
            (r for r in obs if not fit[r[0]]), pred, strict=True
        ):
            rows[i]["observations"].append(
                {
                    "address": list(addr),
                    "role": c,
                    "ratio": val,
                    "receiver": length,
                    "pred": y.tolist(),
                }
            )
        if active % 20 == 0:
            print(active, flush=True)
    return list(rows.values()), active


def scores(row):
    o = row["observations"]
    y = np.asarray([v["pred"] for v in o])
    t = np.asarray([v["ratio"] for v in o])[:, None]
    r = np.asarray([v["receiver"] for v in o])[:, None]
    hits = np.abs(y - t) * r / t <= 3
    return np.mean(np.abs(np.log(y / t)), axis=0), hits.sum(0), hits.all(0)


def intervals(delta):
    rng = np.random.default_rng(1212)
    means = []
    for _ in range(100):
        idx = rng.integers(len(delta), size=(100, len(delta)))
        means.append(delta[idx].mean(axis=1))
    return np.quantile(np.concatenate(means), [0.025, 0.975], axis=0)


def advance(err, total):
    return int(
        all(err["detail"] < err[k] for k in ("base", "repeat", "coarse", "shift"))
        and total["detail"] > max(total["base"], total["shift"])
    )


def tables(rows, active):
    use = [r for r in rows if r["observations"]]
    full = np.array([len(r["observations"]) == r["total"] for r in use])
    e, h, s = map(np.array, zip(*(scores(r) for r in use), strict=True))
    j = ARMS.index("base")
    de = e - e[:, j, None]
    ds = (s.astype(float) - s[:, j, None]) * 100
    ci = intervals(np.column_stack((de, ds)))
    stats = []
    for k, m in enumerate(ARMS):
        stats.append(
            {
                "method": m,
                "log_mae": round(e[:, k].mean(), 9),
                "hits": int(h[:, k].sum()),
                "complete": int(s[:, k].sum()),
                "full_complete": int(s[full, k].sum()),
                "gains": int((ds[:, k] > 0).sum()),
                "losses": int((ds[:, k] < 0).sum()),
                "error_change": round(de[:, k].mean(), 9),
                "error_lo": round(ci[0, k], 9),
                "error_hi": round(ci[1, k], 9),
                "change_pp": round(ds[:, k].mean(), 6),
                "lo_pp": round(ci[0, k + len(ARMS)], 6),
                "hi_pp": round(ci[1, k + len(ARMS)], 6),
            }
        )
    summary = {
        "held": len(rows),
        "gather_designs": sum(r["total"] > 0 for r in rows),
        "eligible_designs": len(use),
        "fully_covered": int(full.sum()),
        "requests": sum(r["total"] for r in rows),
        "eligible_requests": sum(len(r["observations"]) for r in use),
        "addresses": active,
        "advance": advance(
            dict(zip(ARMS, e.mean(0), strict=True)),
            dict(zip(ARMS, s.sum(0), strict=True)),
        ),
    }
    return {"detail_errors.csv": stats, "detail_coverage.csv": [summary]}


def run(features, root, paired, tower, cells, folder, published):
    private(root)
    torch.set_num_threads(1)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prior": prev.protocol(features, paired),
        "bands": ARCHIVE,
        "pool": digest(Path(bands.__file__)),
        "visual": digest(Path(vis.__file__)),
        "paired": vis.x.PAIRING,
    }
    if (
        digest(paired / "paired.json") != vis.x.PAIRING
        or digest(paired / "program.train.jsonl")
        != read(paired / "paired.json")["train"]["program"]["sha256"]
    ):
        raise ValueError("Wrong pairing")
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol mismatch")
    for part, n in (("first", 128), ("all", 10000)):
        if published:
            prev.base.check(out, part)
        if part == "all":
            prev.base.check(out, "first")
        ids, obs = observations(paired, n)
        fit = np.array([not held(v) for v in ids])
        print(n, int(fit.sum()), flush=True)
        data = images(features, tower, cells, folder, fit)
        rows, active = evaluate(ids, obs, data, fit, 4 if n == 128 else 64)
        del data
        reports = tables(rows, active)
        f = out / (part + "_predictions.json")
        obj = {"source": digest(out / "protocol.json"), "active": active, "rows": rows}
        if not published:
            record_json(f, obj)
            finish(out, part, {f.name: digest(f)}, reports)
        if read(f) != obj:
            raise ValueError("Changed predictions")
        prev.base.check(out, part)
        for name, table in reports.items():
            if render(table) != (out / part / name).read_bytes() or (
                published
                and part == "all"
                and render(table) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Report drift")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "root", "paired", "tower", "cells", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

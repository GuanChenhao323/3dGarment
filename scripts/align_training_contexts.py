"""Generate training contexts and bind only unambiguous cyclic panel and stitch matches."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import SCALE, draw
from predict_serial_plain import render
from predict_stitch_program import digest, read, record_json
from scipy.optimize import linear_sum_assignment
from score_stitch_program import parse_output
from seam_fragments import signature
from train_pair_readout import backbone, helpers

from sewable.eval.metrics import match_edges, match_panels
from sewable.gen.stitch_program import compact

BLOCK = 128
MIN_AUDIT = 0.95


def cyclic(pred, ref):
    """Mutual unique best shape and phase, without names, label values or stitch order."""

    def index(obj):
        bysize = defaultdict(list)
        for p in obj["panels"]:
            a = np.asarray(p["verts"], float)
            if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all() or len(a) < 3:
                raise ValueError("Invalid panel")
            bysize[len(a)].append((p["name"], a - a.mean(0)))
        return bysize

    x, y = index(pred), index(ref)
    result = {}
    for n in sorted(x.keys() & y.keys()):
        u, a = zip(*x[n], strict=True)
        v, b = zip(*y[n], strict=True)
        a, b = np.array(a), np.array(b)
        k = np.arange(n)
        shifts = b[:, (k[:, None] + k) % n, :]
        cost = np.mean(np.sum((a[:, None, None] - shifts[None]) ** 2, axis=-1), axis=-1)
        best = cost.min(2)
        for i, j in zip(*linear_sum_assignment(best), strict=True):
            c = best[i, j]
            if (
                np.count_nonzero(cost[i] <= c + 1e-6) != 1
                or np.count_nonzero(cost[:, j] <= c + 1e-6) != 1
            ):
                continue
            shift = int(cost[i, j].argmin())
            for t in range(n):
                result[u[i], t] = (v[j], (t + shift) % n)
    return result


def bind(pred, ref, edges):
    if len(set(edges.values())) != len(edges):
        raise ValueError("Ambiguous edge")
    targets = {}
    for i, (a, b, f) in enumerate(ref["stitches"]):
        for reverse, (s, t) in enumerate(((a, b), (b, a))):
            key = (tuple(s), tuple(t), f)
            if key in targets:
                raise ValueError("Duplicate stitch")
            targets[key] = (i, reverse)
    result = []
    for j, (a, b, f) in enumerate(pred["stitches"]):
        hit = targets.get((edges.get(tuple(a)), edges.get(tuple(b)), f))
        if hit is not None:
            result.append([j, *hit])
    if len({t for _, t, _ in result}) != len(result):
        raise ValueError("Duplicated supervision")
    return result


def audit(pred, ref):
    p, q = [parse_output(compact(obj), "geometry")[0] for obj in (pred, ref)]
    edges = {}
    for a, b, _ in match_panels(p, q)["pairs"]:
        for i, j in match_edges(p.panels[a], q.panels[b]).items():
            edges[a, i] = (b, j)
    return bind(pred, ref, edges)


def case(net, x, path, rank, steps, vals, check):
    row = {
        "rank": rank,
        "actions": path["actions"],
        "status": path["status"],
        "pairs": [],
        "predicted": 0,
        "same": False,
    }
    if path["status"] != "ok":
        return row
    tokens = steps[:, 0].tolist()
    item = render(net, x, path, rank)
    row["status"] = item["status"]
    if row["status"] != "ok":
        return row
    pred = item["geometry"]
    ref, _ = draw(tokens, steps[:, 4], np.sinh(vals.astype(float)) * SCALE)
    row["same"] = path["actions"] == tokens
    row["predicted"] = len(pred["stitches"])
    row["pairs"] = bind(pred, ref, cyclic(pred, ref))
    if check:
        row["audit"] = audit(pred, ref)
    return row


def tally(rows):
    c = Counter(
        n=0,
        valid=0,
        same=0,
        predicted=0,
        matched=0,
        changed=0,
        reversed=0,
        audited=0,
        confirmed=0,
        conflict=0,
        unsupported=0,
        changed_audited=0,
        changed_confirmed=0,
        changed_conflict=0,
        changed_unsupported=0,
    )
    for r in rows:
        c["n"] += 1
        if r["status"] != "ok":
            c[r["status"]] += 1
            continue
        c["valid"] += 1
        c["same"] += int(r["same"])
        c["predicted"] += r["predicted"]
        c["matched"] += len(r["pairs"])
        if not r["same"]:
            c["changed"] += len(r["pairs"])
        c["reversed"] += sum(v[2] for v in r["pairs"])
        if "audit" in r:
            other = {k: (t, s) for k, t, s in r["audit"]}
            for k, t, s in r["pairs"]:
                key = (
                    "unsupported"
                    if k not in other
                    else ("confirmed" if other[k] == (t, s) else "conflict")
                )
                c["audited"] += 1
                c[key] += 1
                if not r["same"]:
                    c["changed_audited"] += 1
                    c["changed_" + key] += 1
    return dict(c)


def eligible(counts):
    n = counts["changed_audited"]
    return n >= 100 and counts["changed_confirmed"] / n >= MIN_AUDIT


def run(features, data, serial, plain, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    meta = read(data / "protocol.json")
    if (
        cfg["pilot"]
        or len(x) != 10000
        or digest(data / "shapes.npz") != meta["files"]["shapes.npz"]
    ):
        raise ValueError("Training cohort changed")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        steps, values, offsets = (z[k] for k in ("steps", "values", "offsets"))
    if (
        len(offsets) != len(x) + 1
        or offsets[-1] != len(steps)
        or len(steps) != len(values)
    ):
        raise ValueError("Shapes missing")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "dependencies": signature(
                ("predict_serial_plain", "predict_anonymous", "score_stitch_program")
            ),
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "source": digest(plain / "done.json"),
            "training": cfg,
            "data": digest(data / "protocol.json"),
            "block": BLOCK,
            "audit_min": MIN_AUDIT,
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        gate = read(out / "first.json")
        if gate["source"] != stamp or not eligible(gate["counts"]):
            raise ValueError("Insufficient correspondence evidence")
    files = {}
    total = Counter()
    for start in range(0, BLOCK if first else len(x), BLOCK):
        name = f"train_{start:05d}.json"
        dest = out / name
        end = min(len(x), start + BLOCK)
        if not dest.exists():
            paths = net.propose(x[start:end], True)
            rows = []
            for i, path in enumerate(paths, start):
                a, b = offsets[i : i + 2]
                rows.append(
                    case(
                        net,
                        x[i : i + 1],
                        path,
                        i + 1,
                        steps[a:b],
                        values[a:b],
                        start == 0,
                    )
                )
            record_json(dest, {"source": stamp, "rows": rows})
        block = read(dest)
        if block["source"] != stamp or [r["rank"] for r in block["rows"]] != list(
            range(start + 1, end + 1)
        ):
            raise ValueError("Changed record")
        files[name] = digest(dest)
        if start == 0 and not first and gate["files"] != files:
            raise ValueError("Different audit")
        total.update(tally(block["rows"]))
        if start % (8 * BLOCK) == 0:
            print(end, total["valid"], total["changed"], flush=True)
    record_json(
        out / ("first.json" if first else "done.json"),
        {"source": stamp, "files": files, "counts": dict(total)},
    )
    print("complete", dict(total), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

"""Evaluate additive visual changes on independent development graph contrasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from boundary_bundles import encode
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_components import components, footprint
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import evaluate_exchange as ev
from experiments.structure import exchanged_training as fit
from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

SPEC = Path("docs/exchange-displacements.md")
FOLDER = "exchange_displacements"


def closest(d, allowed):
    good = np.flatnonzero(allowed & (d > 0))
    return good[d[good] == d[good].min()] if len(good) else good


def measure(observed, estimate):
    x, y = map(float, (observed @ observed, estimate @ estimate))
    if not x or not y:
        return None
    dot = float(observed @ estimate)
    return (int(dot > 0), dot / np.sqrt(x * y), (x + y - 2 * dot) / x)


def contrasts(i, codes, counts, panels, ids, ports, synthetic, x, perm):
    d = np.sum(codes[i] != codes, axis=1)
    masks = {
        "any": np.ones(len(codes), bool),
        "panels": (codes[:, panels] == codes[i, panels]).all(1),
        "counts": (counts == counts[i]).all(1),
    }
    result = {}
    for tag, allowed in masks.items():
        rows = []
        for j in closest(d, allowed):
            single = False
            if ids[i] is not None and ids[j] is not None:
                _, pieces = components(ids[i], ids[j], ports, panels)
                single = len(pieces) == 1
            a = x[i] - x[j]
            b = synthetic[i] - synthetic[j]
            s = x[(i + 250) % 500] - x[(j + 250) % 500]
            rows.append(
                {
                    "peer": int(j) + 1,
                    "distance": int(d[j]),
                    "single": bool(single),
                    "transport": measure(a, b),
                    "permuted": measure(a, b[perm]),
                    "shifted": measure(s, b),
                }
            )
        result[tag] = rows
    return result


def summary(rows):
    out = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if len(g) != n:
            raise ValueError("Missing anchor")
        for policy in ("any", "panels", "counts"):
            for one in (0, 1):
                for arm in ("transport", "permuted", "shifted"):
                    stats = []
                    total = zeros = 0
                    for r in g:
                        v = [
                            u[arm] for u in r["pairs"][policy] if not one or u["single"]
                        ]
                        total += len(v)
                        zeros += v.count(None)
                        if len(v) > v.count(None):
                            stats.append(
                                np.mean(
                                    [item for item in v if item is not None], axis=0
                                )
                            )
                    out.append(
                        {
                            "support": tag,
                            "policy": policy,
                            "single": one,
                            "arm": arm,
                            "n": n,
                            "eligible": len(stats),
                            "pairs": total,
                            "zeros": zeros,
                            **{
                                k: round(z * 1e6) if len(stats) else -1
                                for k, z in zip(
                                    ("positive_ppm", "cosine_ppm", "mse_ppm"),
                                    np.mean(stats, axis=0) if stats else [0] * 3,
                                    strict=True,
                                )
                            },
                        }
                    )
    z = {
        r["arm"]: r
        for r in out
        if r["support"] == "novel" and r["policy"] == "counts" and not r["single"]
    }
    q = z["transport"]
    reuse = bool(
        q["eligible"]
        and all(r["eligible"] == q["eligible"] for r in z.values())
        and q["mse_ppm"] < 1000000
        and q["positive_ppm"]
        > max(z[k]["positive_ppm"] for k in ("permuted", "shifted"))
    )
    return {"editdelta_scores.csv": out, "editdelta_gate.csv": [{"reuse": int(reuse)}]}


def inputs(features, data, serial, plain, root, paired, refs):
    x, _, _, fits, dec = ev.workspace(features, data, serial, plain, root, paired)
    _, train, cfg = fit.backbone(features, data, serial, plain, "train")
    keys, vocab, y, _ = fit.train_rows(data, paired, cfg, 10000)
    if keys != dec.keys or vocab != dec.vocab:
        raise ValueError("Menu drift")
    n = int(dec.codes.max() + 1)
    w = fit.ridge(dec.codes[y.numpy()], train.numpy(), n)
    if any(fit.checksum(w) != m["info"]["map"] for m in fits["fits"].values()):
        raise ValueError("Map drift")
    geom = paired / "geometry.val.jsonl"
    prev = root / ev.STUDY / "grade"
    ev.base.check(prev, "all")
    m = read(prev / "protocol.json")
    if not (
        m["geometry"] == digest(geom)
        and m["references"] == digest(refs)
        and m["code"] == digest(Path(ev.__file__))
        and m["fit"] == digest(root / fit.STUDY / "all/done.json")
        and (prev / "all/exchanged_gate.csv").read_text().splitlines()
        == ["repeat", "0"]
    ):
        raise ValueError("Different validation set")
    codes = []
    ids = []
    totals = []
    for r in records(geom):
        g = json.loads(target_of(r))
        codes.append(ev.broad(dec, g))
        opts = encode(g)
        totals.append([len(g["panels"]), len(g["stitches"])])
        try:
            selected = np.array(
                [
                    a + v.index(opts.get(k, ()))
                    for a, k, v in zip(dec.offsets[:-1], keys, vocab, strict=True)
                ]
            )
        except ValueError:
            selected = None
        if selected is not None and tuple(dec.codes[selected]) != codes[-1]:
            raise ValueError("Wrong totals")
        ids.append(selected)
    if len(codes) != 500:
        raise ValueError("Wrong cohort")
    codes = np.array(codes)
    synthetic = fit.indicators(codes, n) @ w
    return (
        codes,
        np.array(totals),
        dec.panels,
        ids,
        footprint(dec),
        synthetic,
        x.numpy().astype(float),
        np.random.default_rng(1217).permutation(x.size(1)),
    )


def run(features, data, serial, plain, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args = inputs(features, data, serial, plain, root, paired, refs)
    prev = root / ev.STUDY / "grade"
    index = read(prev / "all/done.json")["files"]
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": digest(Path(fit.__file__)),
        "baseline": digest(Path(ev.__file__)),
        "grade": digest(prev / "all/done.json"),
        "features": fit.checksum(args[5]),
    }
    d = root / FOLDER
    part = "first" if first else "all"
    if first:
        d.mkdir(exist_ok=True)
        record_json(d / "protocol.json", stamp)
    else:
        ev.base.check(d, "first")
        if read(d / "protocol.json") != stamp:
            raise ValueError("Pilot drift")
    if published:
        ev.base.check(d, part)
    rows = []
    saved = {}
    for i in PILOT if first else range(1, 501):
        r = checked(prev, index, i)
        name = f"case_{i:03d}.json"
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "input": index[name],
                    "source": digest(d / "protocol.json"),
                    "unseen": r["unseen"],
                    "novel": r["novel"],
                    "pairs": contrasts(i - 1, *args),
                }
            )
        )
        if published or not first and i in PILOT:
            if row != read(d / name):
                raise ValueError("Record drift")
        else:
            record_json(d / name, row)
        rows.append(row)
        saved[name] = digest(d / name)
    extra = summary(rows) if not first else {}
    if not published:
        finish(d, part, saved, extra)
    for k, v in extra.items():
        p = d / part / k
        if (
            p.read_bytes() != render(v)
            or published
            and p.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Report drift")
        print(k, digest(p))
    print(part, digest(d / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    group = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        group.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

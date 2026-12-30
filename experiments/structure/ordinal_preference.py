"""Attribute lost matches to representation, scoring and tie resolution."""

import argparse
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import compile_actions
from predict_stitch_program import digest, read

from experiments.structure import grade_ordinal_cover as grade
from experiments.structure import ordinal_cover as rank
from experiments.structure import predict_boundary_energy as shared

fit = shared.fit
dec = shared.dec
store = shared.store

pred = grade.pred
STUDY = "ordinal_preference_v3"
SPEC = Path("docs/ordinal-preference.md")
PLANS = "920baca259ddfa4de12c89b4969df2f3e8ed7da0995a71545ded5422e9aaabfb"
SCORES = "75c9901dee46f37a0998bb8aad1f9e93191bc33894e83acd5f3fb28b52d8cdbf"
prior = shared.prior


def alternatives(model, base):
    groups = []
    ports = {}
    source = True
    for j, (k, v, pick) in enumerate(
        zip(model.keys, model.base, base["picks"], strict=True)
    ):
        start = model.decoder.offsets[j]
        if len(k) == 1:
            ports[k[0]] = rank.positions(v[pick])
            groups.append([start + pick])
            continue
        original = v[pick]
        desired = tuple(
            (ports[k[0]].index(x), ports[k[1]].index(y), f) for x, y, f in original
        )
        matches = [start + i for i, r in enumerate(model.rank[j]) if r == desired]
        if not matches:
            return None, False
        source = source and bool(
            np.any(model.mapping[matches] == model.offsets[j] + pick)
        )
        groups.append(matches)
    return groups, source


def category(delta, same):
    if delta < -1e-5:
        raise ValueError("Better feasible Height found")
    return "strict" if delta > 1e-5 else "same" if same else "other"


def inspect(model, bank, raw, z, base, plan, arm, options, source):
    scores = z[model.mapping].astype(float)
    if arm == "split":
        scores += model.logfreq
    idx = model.decoder.offsets[:-1] + np.array(plan["rank_picks"])
    maxima = np.maximum.reduceat(scores, model.decoder.offsets[:-1])
    ids, r, actual, flags = model.transport(plan["rank_picks"])
    rebuilt = model.attach_view(actual, ids, bank, raw)
    compact = model.attach_view(r, ids, bank, raw)
    if (
        any(rebuilt[k] != plan[k] for k in rebuilt)
        or any(flags[k] != plan[k] for k in flags)
        or any(rebuilt[k] != compact[k] for k in ("operations", "mode", "slots"))
        or abs(float((maxima - scores[idx]).sum()) - plan["regret"]) > 1e-6
    ):
        raise ValueError("Ordinal replay drift")
    if options is None:
        return "absent"
    best = np.array([max(s, key=lambda i: scores[i]) for s in options])
    _, _, check, _ = model.transport((best - model.decoder.offsets[:-1]).tolist())
    if (
        compile_actions(check) != base["actions"]
        or sorted(k[0] for k, v in check.items() if len(k) == 1 and v) != base["slots"]
    ):
        raise ValueError("Wrong reconstruction")
    same = ids == base["picks"]
    delta = float((scores[idx] - scores[best]).sum())
    if arm == "rank" and source and same and delta > 1e-5:
        raise ValueError("Impossible strict gain")
    return category(delta, same)


def tables(rows):
    result = []
    for g, n in (("all", 500), ("novel", 42)):
        seq = [x for x in rows if g == "all" or x[g]]
        if len(seq) != n:
            raise ValueError("Population")
        for arm in rank.ARMS:
            for metric in ("oriented", "exact"):
                losses = [x for x in seq if x["policies"][arm][metric]]
                strict = [x for x in losses if x["policies"][arm]["reason"] == "strict"]
                result.append(
                    {
                        "group": g,
                        "arm": arm,
                        "metric": metric,
                        "n": n,
                        "feasible": sum(x["possible"] for x in seq),
                        "own": sum(x["own_source"] for x in seq),
                        "lost": len(losses),
                        **{
                            k: sum(x["policies"][arm]["reason"] == k for x in losses)
                            for k in ("absent", "same", "other", "strict")
                        },
                        "same_roster": sum(
                            not x["policies"][arm]["roster"] for x in strict
                        ),
                        "same_links": sum(
                            not x["policies"][arm]["links"]
                            and not x["policies"][arm]["roster"]
                            for x in strict
                        ),
                        "stable_links": sum(
                            not x["policies"][arm]["links"]
                            and not x["policies"][arm]["roster"]
                            for x in losses
                        ),
                        "same_options": sum(
                            x["policies"][arm]["same_options"] for x in losses
                        ),
                    }
                )
    return {"ordinal_preference.csv": result}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = dec.backbone(features, data, serial, plain, "train")
    keys, vocab, y, _ = fit.reg.train_rows(data, paired, cfg, 10000)
    baseline = root / "regional_fit/all"
    m = read(baseline / "done.json")
    if fit.reg.compact([keys, vocab]) != fit.reg.compact([m["keys"], m["vocab"]]):
        raise ValueError("Changed alphabet")
    info = root / fit.height.STUDY / "all"
    rec = read(info / "done.json")
    if (
        rec["orders"] != cfg["orders"]
        or rec["n"] != 10000
        or any(
            digest(baseline / (k + ".npy")) != m["state"][k] for k in ("mean", "std")
        )
    ):
        raise ValueError("Changed preprocessing")
    state = {
        k: np.load(baseline / (k + ".npy"), allow_pickle=False) for k in ("mean", "std")
    }
    x, _ = fit.reg.visual(features, tower, cells, "val", 500, state)
    net = dec.restore(fit.prior.controls.make(m["width"], rec["bands"]), info, "height")
    z = prior.logits(net, x, False)
    raw = z.numpy()
    merged = dec.pool(z, torch.tensor(m["parent"]), len(m["bank"])).numpy()

    model = rank.Ordinal(keys, vocab, y.numpy())
    ref = read(root / pred.STUDY / "protocol.json")
    if (
        ref["code"] != digest(Path(pred.__file__))
        or ref["dictionary"] != model.info
        or ref["paired"] != cfg["paired"]
        or ref["fit"] != digest(info / "done.json")
        or ref["modules"][0] != digest(Path(rank.__file__))
    ):
        raise ValueError("Source drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": {prior.STUDY: pred.CONTROL, pred.STUDY: PLANS, grade.STUDY: SCORES},
        "modules": [digest(Path(v.__file__)) for v in (rank, prior, dec, grade, store)],
    }

    def process(i, items, sig):
        anchor, plans, stats = items
        if plans["input"][prior.STUDY] != sig[prior.STUDY] or any(
            stats["input"][k] != sig[k] for k in (prior.STUDY, pred.STUDY)
        ):
            raise ValueError("Different cases")
        base = anchor["plans"]["height"]
        options, source = alternatives(model, base)
        row = {
            "policies": {},
            "possible": options is not None,
            "own_source": source,
            "novel": stats["novel"],
        }
        for arm in rank.ARMS:
            q = plans["plans"][arm]
            changes = grade.changes(q, base)
            if changes != stats["changes"][arm]:
                raise ValueError("Changed comparison")
            reason = inspect(
                model,
                m["bank"],
                raw[i - 1],
                merged[i - 1],
                base,
                q,
                arm,
                options,
                source,
            )
            out = stats["outputs"]
            row["policies"][arm] = {
                **changes,
                "reason": reason,
                "same_options": q["picks"] == base["picks"],
                **{
                    k: bool(out["height"][k] and not out[arm][k])
                    for k in ("oriented", "exact")
                },
            }
        if set(row) & {"source", "rank", "input"}:
            raise ValueError("Reserved case metadata")
        return row

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.height.ARGS:
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

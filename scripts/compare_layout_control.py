"""Report the effect of supplying the ordered panel lengths, with a shifted-image control."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diagnose_slots import pair_graph, truth
from layout_control import decode, slot_scores, training
from predict_anonymous import models_and_data
from predict_slots import models, pairings
from predict_stitch_program import digest, read, record_json
from score_slots import inputs
from summarize_visual_mates import interval, write

BASE = ("serial", "parallel")
CONDITIONS = (
    "serial_layout",
    "serial_shift",
    "parallel_layout",
    "parallel_shift",
    "lookup",
)
SHAPE = ("valid", "count", "ordered", "multiset", "connectivity", "exact")
SCORES = ("sewn_f1", "pair_f1", "flip_f1")


def structural(sizes, pairs, target, keys, valid):
    return {
        "valid": int(valid),
        "count": int(valid and len(sizes) == len(target)),
        "ordered": int(valid and sizes == target),
        "multiset": int(valid and sorted(sizes) == sorted(target)),
        "connectivity": int(valid and pair_graph(sizes, pairs, True) == keys[0]),
        "exact": int(valid and pair_graph(sizes, pairs) == keys[1]),
    }


def compare(data):
    rows = []
    contrasts = []
    for support in ("total", "seen", "unseen"):
        group = [
            r
            for r in data
            if support == "total" or r["unseen"] == int(support == "unseen")
        ]
        if not group:
            continue
        meta = {
            "support": support,
            "n": len(group),
            "train_ordered": sum(r["train_ordered"] for r in group),
            "train_multiset": sum(r["train_multiset"] for r in group),
        }
        for name in BASE + CONDITIONS:
            items = [r[name] for r in group]
            rows.append(
                {
                    **meta,
                    "method": name,
                    **{k: sum(r[k] for r in items) for k in SHAPE},
                    **{
                        k: sum(r[k] for r in items) if name in CONDITIONS else ""
                        for k in ("tp", "oriented_tp", "pred", "target")
                    },
                    **{
                        k
                        + "_ppm": (
                            round(1e6 * np.mean([r[k] for r in items]))
                            if name in CONDITIONS
                            else ""
                        )
                        for k in SCORES
                    },
                }
            )
        for a, b in (
            ("parallel", "serial"),
            ("parallel_layout", "serial_layout"),
            *[(x + "_layout", y) for x in BASE for y in (x, x + "_shift", "lookup")],
        ):
            metrics = ("exact", "connectivity") + (
                SCORES if a in CONDITIONS and b in CONDITIONS else ()
            )
            diff = np.array([[t[a][k] - t[b][k] for k in metrics] for t in group])
            for k, v, (mean, lo, hi) in zip(
                metrics, diff.T, interval(diff), strict=True
            ):
                contrasts.append(
                    {
                        "support": support,
                        "n": len(group),
                        "method": a,
                        "control": b,
                        "metric": k,
                        "higher": int((v > 0).sum()),
                        "lower": int((v < 0).sum()),
                        "tied": int((v == 0).sum()),
                        "diff_ppm": mean,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return rows, contrasts


@torch.no_grad()
def run(
    paired,
    refs,
    features,
    data,
    serial_fit,
    serial_pred,
    slot_fit,
    slot_pred,
    out,
    first,
):
    torch.set_num_threads(1)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases, _, unseen = inputs(paired, refs, slot_pred)
    serial, x, weights = models_and_data(features, data, serial_fit)
    nets, other, proof = models(features, data, slot_fit)
    info = read(serial_pred / "protocol.json")
    s = read(slot_pred / "protocol.json")
    if (
        info["training"] != weights
        or info["data"] != digest(data / "protocol.json")
        or info["model"] != digest(serial_fit / "protocol.json")
        or info["code"] != digest(Path(__file__).with_name("predict_anonymous.py"))
        or info["paired"] != digest(paired / "paired.json")
        or s["source"] != digest(slot_fit / "protocol.json")
        or s["training"] != proof
        or any(digest(serial_pred / f) != h for f, h in info["files"].items())
        or not torch.equal(x, other)
        or len(x) != len(cases)
        or read(serial_fit / "program/done.json")["orders"]
        != read(slot_fit / "program/done.json")["orders"]
        or digest(data / "shapes.npz")
        != read(data / "protocol.json")["files"]["shapes.npz"]
    ):
        raise ValueError("Paired inputs changed")
    with np.load(data / "shapes.npz", allow_pickle=False) as a:
        library, multiset = training(a["steps"], a["offsets"])
    n = 8 if first else len(x)
    proposals = read(serial_pred / "program/legal/draw.json")
    if len(proposals) != len(x):
        raise ValueError("Missing predictions")
    targets = [truth(json.loads(r["geometry_text"])) for r in cases[:n]]
    sizes = [v[0] for v in targets]
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "serial": digest(serial_pred / "protocol.json"),
            "parallel": digest(slot_pred / "done.json"),
            "refs": digest(refs),
            "helpers": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "layout_control",
                    "diagnose_slots",
                    "score_slots",
                    "predict_anonymous",
                    "predict_slots",
                    "summarize_visual_mates",
                )
            },
        },
    )
    net = nets["program"]
    aligned = decode(serial["program"], x[:n], sizes)
    shifted = decode(serial["program"], x.roll(1, 0)[:n], sizes)
    rows = []
    for i, (layout, tgt) in enumerate(targets):
        path = out / f"case_{i+1:03d}.json"
        if not path.exists():
            keys = (pair_graph(layout, tgt, True), pair_graph(layout, tgt))
            ref = tuple(layout)
            row = {
                "rank": i + 1,
                "unseen": unseen[i],
                "train_ordered": int(ref in library),
                "train_multiset": int(tuple(sorted(layout)) in multiset),
            }
            for label, source in zip(
                BASE,
                (proposals[i], read(slot_pred / "program" / path.name)["draw"]),
                strict=True,
            ):
                if source["rank"] != i + 1:
                    raise ValueError("Proposal rank")
                valid = source["status"] == "ok"
                lengths, links = truth(source["geometry"]) if valid else ([], [])
                row[label] = structural(lengths, links, layout, keys, valid)
            options = {
                "serial_layout": aligned[i],
                "serial_shift": shifted[i],
                "lookup": library.get(ref, ()),
            }
            for label, j in (
                ("parallel_layout", i),
                ("parallel_shift", (i - 1) % len(x)),
            ):
                pairs, flips, _, _ = pairings(
                    net, net.encoder(x[j : j + 1]), "program", layout
                )
                options[label] = [
                    (a, b, f) for (a, b), f in zip(pairs, flips, strict=True)
                ]
            for k, links in options.items():
                row[k] = {
                    **structural(layout, links, layout, keys, bool(links)),
                    **slot_scores(links, tgt),
                }
            row["links"] = options
            record_json(path, row)
        row = read(path)
        if (
            row["rank"] != i + 1
            or row["unseen"] != unseen[i]
            or row["links"]["serial_layout"] != [list(p) for p in aligned[i]]
            or row["links"]["serial_shift"] != [list(p) for p in shifted[i]]
        ):
            raise ValueError("Changed prefix")
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(i + 1, flush=True)
    summary, contrasts = compare(rows)
    d = out / ("first" if first else "all")
    d.mkdir(exist_ok=False)
    write(d / "summary.csv", summary)
    write(d / "contrasts.csv", contrasts)
    print("complete", len(rows), len(summary), len(contrasts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "features",
        "data",
        "serial_fit",
        "serial_pred",
        "slot_fit",
        "slot_pred",
        "out",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

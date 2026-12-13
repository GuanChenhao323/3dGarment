"""Privileged decomposition of within-panel order, flip, side and live addressing."""

import argparse
import json
from pathlib import Path

import torch
from anonymous_pattern import CLOSE, OPEN, PAD, START, VOCAB, context, supervision
from audit_prefix_addresses import analyze
from audit_stitch_novelty import records
from beam_prefix import load
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import structure

from sewable.gen.train import target_of

MODES = ("order", "side", "flip", "opening", "pointer", "all")


def permit(target, live, mode):
    if mode not in MODES:
        raise ValueError("Unknown intervention")
    v = torch.arange(VOCAB)
    t = target[:, None]
    allow = t == v
    if mode not in ("all", "pointer"):
        allow |= (t >= CLOSE) & (v >= CLOSE) & (v < CLOSE + live[:, None])
    if mode not in ("all", "opening"):
        op = (t >= OPEN) & (t < CLOSE) & (v >= OPEN) & (v < CLOSE)
        if mode == "side":
            op &= (t - OPEN) // 2 == (v - OPEN) // 2
        if mode == "flip":
            op &= (t - OPEN) % 2 == (v - OPEN) % 2
        allow |= op
    return allow


@torch.no_grad()
def replay(net, x, tokens):
    if net.training or len(x) != len(tokens):
        raise ValueError("Expected paired evaluation inputs")
    # Action classes determine all counts, independent of partner or orientation.
    states = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(context(t)) for t in tokens], batch_first=True
    )
    truth = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(t) for t in tokens], batch_first=True, padding_value=PAD
    )
    n = len(x)
    image = net.image(x).repeat(len(MODES), 1)
    memory = None
    prev = torch.full((len(image), 1), START)
    outputs = []
    for j in range(truth.size(1)):
        idx = states[:, j, :3].repeat(len(MODES), 1)
        h, memory = net.forward_plan(net.features(image, prev, idx[:, None]), memory)
        scores = net.next_event(h[:, 0])
        if not torch.isfinite(scores).all():
            raise ValueError("Invalid output")
        keep = torch.cat([permit(truth[:, j], states[:, j, 2], m) for m in MODES])
        prev = scores.masked_fill(~keep, -torch.inf).argmax(1, keepdim=True)
        outputs.append(prev.view(len(MODES), n))
    decoded = torch.stack(outputs, -1)
    rows = []
    for i, t in enumerate(tokens):
        row = {m: decoded[k, i, : len(t)].tolist() for k, m in enumerate(MODES)}
        if row["all"] != t or any(context(v) != context(t) for v in row.values()):
            raise ValueError("Invalid forced trajectory")
        rows.append(row)
    return rows


def summarize(rows):
    summary = []
    for name, g in [*groups(rows), ("new_order", [r for r in rows if r["novel"]])]:
        if not g:
            continue
        for m in ("counts", *MODES):
            summary.append(
                {
                    "support": name,
                    "method": m,
                    "n": len(g),
                    **{
                        k: sum(r[m][k] for r in g)
                        for k in ("incidence", "sewn_order", "oriented", "exact")
                    },
                    "gain": sum(r[m]["oriented"] > r["order"]["oriented"] for r in g),
                    "loss": sum(r[m]["oriented"] < r["order"]["oriented"] for r in g),
                }
            )
    return {"summary.csv": summary}


def run(features, data, serial, plain, counts, blind, paired, refs, grade, out, first):
    part = "first" if first else "all"
    n = 8 if first else 500
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg, _ = load(features, data, serial, plain, counts, blind)
    meta = read(grade / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or meta["refs"] != digest(refs)
        or meta["code"] != digest(Path(__file__).with_name("score_panel_counts.py"))
        or not out.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Changed inputs")
    gf = sealed(grade, part)
    cases = cohort(paired, refs)
    geom = list(records(paired / "geometry.val.jsonl"))
    targets = []
    tokens = []
    for case, ref in zip(geom[:n], cases[:n], strict=True):
        obj = json.loads(target_of(case))
        if any(
            case[k] != ref[k] for k in ("design_id", "garment_id", "images", "split")
        ) or structure(obj) != structure(json.loads(ref["geometry_text"])):
            raise ValueError("Reference mismatch")
        targets.append(structure(obj))
        tokens.append(supervision({**obj, "relations": [0] * len(obj["stitches"])})[1])
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_prefix_addresses",
                    "anonymous_pattern",
                    "beam_prefix",
                    "score_prefix_beam",
                    "score_coupled_images",
                )
            ),
            "prefix": digest(blind / "done.json"),
            "grade": digest(grade / "protocol.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "grade": digest(grade / part / "done.json")},
    )
    rows = []
    files = {}
    for start in range(0, n, 16):
        result = replay(net, x[start : min(n, start + 16)], tokens[start : start + 16])
        for i, values in enumerate(result, start):
            base = checked(grade, gf, i + 1)
            row = {
                "rank": i + 1,
                "source": stamp,
                "novel": base["novel"],
                "unseen": base["unseen"],
                "counts": base["reference"],
                "actions": values,
                **{k: analyze(a, tokens[i], targets[i]) for k, a in values.items()},
            }
            if not row["all"]["exact"] or not row["pointer"]["sewn_order"]:
                raise ValueError("Reference replay failed")
            f = out / f"case_{i + 1:03d}.json"
            record_json(f, row)
            files[f.name] = digest(f)
            rows.append(row)
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "counts",
        "blind",
        "paired",
        "refs",
        "grade",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

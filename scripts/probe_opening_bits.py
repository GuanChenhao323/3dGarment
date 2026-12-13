"""Separate record ordering from physical flips and check directed seam recompilation."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from anonymous_pattern import CLOSE, OPEN, context, plan, supervision
from audit_stitch_novelty import records
from beam_anonymous import mask
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from edge_program import meta
from predict_live_address import restore
from predict_part_aux import restore as original
from predict_stitch_program import digest, read, record_json
from probe_live_address import cause, compare
from score_anonymous_beam import shape
from score_live_address import ALL, cohorts
from seam_fragments import signature
from stitch_topology import contour_key, structure
from train_live_address import change
from train_pair_readout import backbone

from sewable.gen.stitch_program import expand
from sewable.gen.train import target_of


def canonical(t):
    return [OPEN + (k - OPEN) % 2 if OPEN <= k < CLOSE else k for k in t]


def normalized(stitches, codes):
    names = sorted({endpoint[0] for s in stitches for endpoint in s[:2]})
    ops = expand(
        {"meta": meta(names, stitches), "panels": names, "stitches": stitches}, codes
    )
    refs = []
    for (a, b, flip), op in zip(stitches, ops, strict=True):
        if op[0] == "seam_equal":
            op[1:3] = sorted(op[1:3])
        refs.append((tuple(sorted((tuple(a), tuple(b)))), flip, op))
    return sorted(refs)


def check_codes(tokens, codes):
    _, s, order = plan(tokens)
    if set(order) != set(codes):
        raise ValueError("Wrong opener keys")
    _, c, seq = plan(canonical(tokens))
    remapped = {}
    for j in order:
        v = codes[j]
        swapped = (tokens[j] - OPEN) // 2
        remapped[j] = [v[0], v[1] ^ swapped, v[2]] if v else 0
    if normalized(s, [codes[j] for j in order]) != normalized(
        c, [remapped[j] for j in seq]
    ):
        raise ValueError("Changed law or flip")
    return remapped


def distinguish(t, pred):
    errors = [(a, b) for a, b in zip(t, pred, strict=True) if a != b]
    cnt = Counter()
    for j, (a, b) in enumerate(errors):
        if cause(a, b) != "attribute":
            continue
        diff = (a - OPEN) ^ (b - OPEN)
        kind = {1: "flip", 2: "order", 3: "both"}[diff]
        cnt[kind] += 1
        if j == 0:
            cnt["first_" + kind] += 1
    return {
        "openings": sum(OPEN <= a < CLOSE for a in t),
        "second": sum(OPEN + 2 <= a < CLOSE for a in t),
        "exact_steps": int(not errors),
        "exact_without_order": int(canonical(t) == canonical(pred)),
        **{
            k: cnt[k]
            for k in (
                "order",
                "flip",
                "both",
                "first_order",
                "first_flip",
                "first_both",
            )
        },
    }


def report(rows):
    table = []
    for tag, g in cohorts(rows):
        for m in ALL:
            for policy in ("aligned", "shift"):
                v = [r[m][policy] for r in g]
                table.append(
                    {
                        "n": len(g),
                        "support": tag,
                        "method": m,
                        "policy": policy,
                        **{k: sum(x[k] for x in v) for k in v[0]},
                    }
                )
    return {"summary.csv": table}


@torch.no_grad()
def run(features, data, serial, plain, prior, fit, paired, grade, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    nets, meta = restore(fit, prior, cfg, x, False)
    nets["plain"] = original(prior, cfg, plain, x, False)["plain"]
    gm, gf = inputs(grade, "all", "probe_live_address")
    src = paired / "program.val.jsonl"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["small"]
        or len(x) != 500
        or cfg["paired"] != digest(paired / "paired.json")
        or digest(src) != read(paired / "paired.json")["val"]["program"]["sha256"]
    ):
        raise ValueError("Wrong inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **gm["helpers"],
                **signature(
                    (
                        "probe_live_address",
                        "score_live_address",
                        "edge_program",
                        "anonymous_pattern",
                        "score_anonymous_beam",
                        "predict_live_address",
                        "audit_stitch_novelty",
                    )
                ),
            },
            "val": digest(src),
            "fit": digest(fit / "done.json"),
            "grade": digest(grade / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, r in enumerate(records(src), 1):
        f = out / f"case_{i:03d}.json"
        old = checked(grade, gf, i)
        obj = json.loads(target_of(r))
        _, tokens, _, _, _, _, codes = supervision(obj)
        check_codes(tokens, codes)
        if r["split"] != "val" or contour_key(*shape(tokens)) != contour_key(
            *structure(obj)
        ):
            raise ValueError("Wrong target")
        state = torch.tensor(context(tokens))
        allowed = mask(state, torch.zeros(len(tokens), dtype=torch.bool))
        row = {
            "rank": i,
            "source": stamp,
            "input": gf[f.name],
            **{k: old[k] for k in ("unseen", "novel", "population")},
        }
        for m in ALL:
            t = change(tokens, m) if m != "plain" else tokens
            a = torch.cat((torch.tensor(t)[:, None], state[:, :3]), dim=1)
            y = nets[m](x[[i - 1, (i - 2) % 500]], a[None].repeat(2, 1, 1), None)
            row[m] = {}
            for k, z in zip(("aligned", "shift"), y, strict=True):
                if compare(t, z, allowed) != old[m][k]:
                    raise ValueError("Different earlier decisions")
                pred = z.masked_fill(~allowed, -torch.inf).argmax(1).tolist()
                row[m][k] = distinguish(t, pred)
        record_json(f, row)
        files[f.name] = digest(f)
        rows.append(row)
        if first and i == 8:
            break
    if len(rows) != (8 if first else 500):
        raise ValueError("Missing cases")
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "prior",
        "fit",
        "paired",
        "grade",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

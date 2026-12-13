"""Probe local action errors on a true history without changing blind generations."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, context, supervision
from audit_stitch_novelty import records
from beam_anonymous import mask
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_live_address import restore
from predict_part_aux import restore as original
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from score_live_address import ALL, cohorts
from seam_fragments import signature
from stitch_topology import contour_key, structure
from train_live_address import change
from train_pair_readout import backbone

from sewable.gen.train import target_of

CAUSES = ("free", "delimiter", "direction", "attribute", "pointer")


def cause(a, b):
    if a == b:
        return "correct"
    if FREE in (a, b):
        return "free"
    if a in (NEXT, END) or b in (NEXT, END):
        return "delimiter"
    if (a < CLOSE) != (b < CLOSE):
        return "direction"
    return "attribute" if a < CLOSE else "pointer"


def compare(t, logits, allowed):
    target = torch.tensor(t)
    if not allowed.gather(1, target[:, None]).all():
        raise ValueError("Invalid prefix")
    logits = logits.masked_fill(~allowed, -torch.inf)
    pred = logits.argmax(1).tolist()
    # Count earlier vocabulary indices before the gold token on exact score ties.
    gold = logits.gather(1, target[:, None])
    rank = 1 + (
        (logits > gold)
        | ((logits == gold) & (torch.arange(logits.size(1)) < target[:, None]))
    ).sum(1)
    failures = [
        (j, cause(a, b)) for j, (a, b) in enumerate(zip(t, pred, strict=True)) if a != b
    ]
    first = failures[0][1] if failures else "correct"
    if len(failures) != int((rank > 1).sum()):
        raise ValueError("Rank mismatch")
    freq = Counter(v for j, v in failures)
    return {
        "actions": len(t),
        "closes": sum(v >= CLOSE for v in t),
        "errors": len(failures),
        "first_step": failures[0][0] + 1 if failures else 0,
        "outside2": int(rank.max() > 2),
        "outside8": int(rank.max() > 8),
        "perfect": int(not failures),
        "pointer_only": int(bool(failures) and set(freq) == {"pointer"}),
        **{"first_" + k: int(first == k) for k in CAUSES},
        **{k: freq[k] for k in CAUSES},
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
    gm, gf = inputs(grade, "all", "score_live_address")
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
                        "score_live_address",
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
        tokens = supervision(obj)[1]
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
            row[m] = {
                k: compare(t, z, allowed)
                for k, z in zip(("aligned", "shift"), y, strict=True)
            }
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

"""Generate causal stitch actions and addressed requests on image-predicted plans."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import (
    CLOSE,
    END,
    FREE,
    MAX_LIVE,
    NEXT,
    OPEN,
    PAD,
    START,
    VOCAB,
    decode_rule,
)
from beam_prefix import load as historical
from compare_vertex_transfer import inputs
from decode_panel_counts import decode
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_panel_counts import extract
from train_planned_stitches import ARMS, assignment, expand_plan, load

from sewable.gen.stitch_program import compact


@torch.no_grad()
def predict(model, x, plans, program):
    if model.training or len(x) != len(plans) or not all(plans):
        raise ValueError("Requires completed plans")
    fixed = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(expand_plan(p)) for p in plans], batch_first=True
    )
    img = model.image(x)
    n = len(x)
    prev = torch.full((n, 1), START)
    states = torch.zeros(n, 3, dtype=torch.long)
    left = fixed[:, 0, :3].clone()
    ended = torch.zeros(n, dtype=torch.bool)
    history = []
    hidden = []
    memory = None
    tok = torch.arange(VOCAB)[None]
    for j in range(fixed.size(1)):
        counts = torch.cat([fixed[:, j], left], 1)
        logits, h, memory = model.step(
            img, prev, states[:, None], counts[:, None], memory
        )
        a, b, c = left.T
        last = fixed[:, j, 9] == 0
        empty = left.sum(1) == 0
        live = states[:, 2]
        legal = (
            ((tok == FREE) & (c > 0)[:, None])
            | ((tok >= OPEN) & (tok < CLOSE) & ((a > 0) & (live < MAX_LIVE))[:, None])
            | ((tok >= CLOSE) & (tok < CLOSE + live[:, None]) & (b > 0)[:, None])
            | ((tok == END) & (empty & last & (live == 0))[:, None])
            | ((tok == NEXT) & (empty & ~last)[:, None])
        )
        legal[ended] = tok == PAD
        if not legal.any(1).all() or not torch.isfinite(logits).all():
            raise ValueError("Decoder lost plan")
        t = logits[:, 0].masked_fill(~legal, -torch.inf).argmax(1)
        history.append(t)
        hidden.append(h[:, 0])
        op = (t >= OPEN) & (t < CLOSE)
        cl = t >= CLOSE
        left -= torch.stack((op, cl, t == FREE), 1).long()
        nxt = t == NEXT
        if nxt.any():
            left[nxt] = fixed[nxt, j + 1, :3]
        states[:, 0] += nxt
        states[:, 1] += t >= FREE
        states[nxt, 1] = 0
        states[:, 2] += op.long() - cl.long()
        ended |= t == END
        prev = t[:, None]
    if not ended.all():
        raise ValueError("Plan incomplete")
    seq = torch.stack(history, 1).tolist()
    feats = torch.stack(hidden, 1)
    rows = []
    for i, stream in enumerate(seq):
        actions = stream[: stream.index(END) + 1]
        if extract(actions) != list(map(tuple, plans[i])):
            raise ValueError("Quotas changed")
        result = {"actions": actions}
        if program:
            start, stop = zip(*assignment(actions), strict=True)
            logits = model.rules(feats[i, list(start)], feats[i, list(stop)])
            result["rules"] = [decode_rule(v) for v in logits.tolist()]
        rows.append(result)
    return rows


def run(features, data, serial, plain, counts, blind, fit, plans, out, first, small):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    hist, x, cfg, _ = historical(features, data, serial, plain, counts, blind)
    nets = load(fit, plain, data, cfg, x, small)
    meta, files = inputs(plans, "all", "beam_panel_plans")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and cfg["paired"] == meta["paired"]
        and meta["plain"] == digest(plain / "done.json")
        and (not small or first)
    ):
        raise ValueError("Unpaired streams")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "train_planned_stitches",
                    "train_panel_counts",
                    "beam_prefix",
                    "decode_panel_counts",
                    "anonymous_pattern",
                    "draw_port_stream",
                    "train_pair_readout",
                )
            ),
            "plans": digest(plans / "all/done.json"),
            "fit": digest(fit / ("first" if small else "all") / "done.json"),
            "small": small,
            "paired": cfg["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "decode_planned_stitches")[1]
    output = {}
    for start in range(113, 121 if first else 501, 8):
        bank = []
        ids = []
        rows = []
        if pilot and start == 113:
            for i in range(start, 121):
                checked(out, pilot, i)
                name = f"case_{i:03d}.json"
                output[name] = digest(out / name)
            continue
        for i in range(start, min(501, start + 8)):
            row = checked(plans, files, i)
            choices = [row["greedy"]["plan"]] + [b["plan"] for b in row["beam"]]
            route = []
            cache = {}
            for p in choices:
                if p is None:
                    route.append(None)
                else:
                    key = compact(p)
                    if key not in cache:
                        cache[key] = len(bank)
                        bank.append(p)
                        ids.append(i - 1)
                    route.append(cache[key])
            rows.append((i, row, route))
        if bank:
            images = x[ids]
            predicted = {
                a: predict(nets[a], images, bank, a == "program") for a in ARMS
            }
            predicted["historical"] = [
                {"actions": r["actions"]} for r in decode(hist, images, bank)
            ]
        for i, row, route in rows:
            name = f"case_{i:03d}.json"
            entries = [
                {a: z[j] for a, z in predicted.items()} if j is not None else {}
                for j in route
            ]
            if (
                entries[0].get("historical", {}).get("actions")
                != row["greedy"]["actions"]
            ):
                raise ValueError("Historical action drift")
            record_json(
                out / name,
                {
                    "rank": i,
                    "source": stamp,
                    "input": files[name],
                    "greedy": entries[0],
                    "beam": entries[1:],
                    "pick": row["pick"],
                },
            )
            output[name] = digest(out / name)
        if (start - 113) % 64 == 0:
            print(start, flush=True)
    finish(out, "first" if first else "all", output)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "counts",
        "blind",
        "fit",
        "plans",
        "out",
    ):
        ap.add_argument(k, type=Path)
    for opt in ("--first", "--small"):
        ap.add_argument(opt, action="store_true")
    run(**vars(ap.parse_args()))

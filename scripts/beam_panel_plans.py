"""Blind width-eight beam over complete opening, closing and free-edge budgets."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import LIMIT, MAX_LIVE
from beam_prefix import load
from compare_vertex_transfer import inputs
from decode_panel_counts import decode, helpers, trained
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_panel_counts import BOS, CAP, STOP, examples, propose

WIDTH = 8


@torch.no_grad()
def beam(model, x, width=WIDTH):
    if model.training or width < 1:
        raise ValueError("Inference only")
    batch = len(x)
    n = batch * width
    image = model.image(x).repeat_interleave(width, 0)
    value = torch.arange(STOP + 1)[None]
    prev = torch.full((n,), BOS)
    rem = torch.zeros(n, 5, dtype=torch.long)
    finished = torch.zeros(n, dtype=torch.bool)
    history = torch.zeros(n, 3 * (LIMIT // 4) + 1, dtype=torch.long)
    score = torch.full((batch, width), -torch.inf)
    score[:, 0] = 0
    mem = None
    base = width * torch.arange(batch)[:, None]
    for step in range(history.size(1)):
        i, j = divmod(step, 3)
        live, closed, used, a, b = rem.T
        row = torch.stack(
            (prev, torch.full_like(prev, j), torch.full_like(prev, i), live), 1
        )
        z, mem = model(image, row[:, None], mem)
        if not torch.isfinite(z).all():
            raise ValueError("Invalid count logits")
        prob = z[:, 0].log_softmax(1)
        if j == 0:
            ok = ((value <= CAP) & ((used[:, None] + 4) <= LIMIT)) | (
                (value == STOP) & ((live == 0) & (closed > 0))[:, None]
            )
        elif j == 1:
            after = (live + a)[:, None] - value
            ok = (value <= CAP) & (after >= 0) & (after <= MAX_LIVE)
        else:
            size = (a + b)[:, None] + value
            ok = (value <= CAP) & (size >= 3) & (used[:, None] + size + 1 <= LIMIT)
        prob.masked_fill_(~ok, -torch.inf)
        prob[finished] = -torch.inf
        prob[finished, 0] = 0
        cand = score[:, :, None] + prob.view(batch, width, -1)
        score, index = cand.flatten(1).topk(width, dim=1)
        parent = (base + index // (STOP + 1)).flatten()
        t = (index % (STOP + 1)).flatten()
        rem = rem[parent]
        history = history[parent]
        finished = finished[parent] | (t == STOP) | ~torch.isfinite(score.flatten())
        history[:, step] = t
        prev = torch.where(finished, 0, t)
        mem = tuple(v.index_select(1, parent) for v in mem)
        if j == 0:
            rem[:, 3] = prev
        elif j == 1:
            rem[:, 4] = prev
        else:
            rem[:, 0] += rem[:, 3] - rem[:, 4]
            rem[:, 1] += rem[:, 4]
            rem[:, 2] += rem[:, 3] + rem[:, 4] + prev + 1
            rem[finished] = 0
        if finished.all():
            break
    result = []
    for i in range(batch):
        rows = []
        for k in range(width):
            idx = i * width + k
            if not finished[idx] or not torch.isfinite(score[i, k]):
                continue
            tokens = history[idx].tolist()
            stop = tokens.index(STOP)
            if stop % 3:
                raise ValueError("Partial panel")
            panels = [tokens[j : j + 3] for j in range(0, stop, 3)]
            examples(panels)
            rows.append(
                {
                    "plan": panels,
                    "logp": float(score[i, k]),
                    "mean": float(score[i, k]) / (stop + 1),
                }
            )
        if len({str(z["plan"]) for z in rows}) != len(rows):
            raise ValueError("Duplicated candidate")
        result.append(rows)
    return result


def run(features, data, serial, plain, counts, blind, fit, old, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    edge, x, cfg, _ = load(features, data, serial, plain, counts, blind)
    model = trained(fit, plain, x, cfg, False)
    oldmeta = read(old / "protocol.json")
    oldfiles = sealed(old, "all")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and oldmeta["helpers"] == helpers()
        and oldmeta["model"] == digest(fit / "done.json")
        and oldmeta["paired"] == cfg["paired"]
        and oldmeta["prefix"] == digest(blind / "done.json")
    ):
        raise ValueError("Counts source mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "train_panel_counts",
                    "beam_prefix",
                    "decode_panel_counts",
                    "anonymous_pattern",
                    "draw_port_stream",
                    "train_pair_readout",
                )
            ),
            "paired": cfg["paired"],
            "archive": digest(old / "all/done.json"),
            "width": WIDTH,
            "plain": digest(plain / "done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "beam_panel_plans")[1]
    files = {}
    for start in range(112, 120 if first else 500, 8):
        images = x[start : start + 8]
        if pilot and start == 112:
            for j in range(113, 121):
                checked(out, pilot, j)
                name = f"case_{j:03d}.json"
                files[name] = digest(out / name)
            continue
        greedy = propose(model, images)
        original = decode(edge, images, greedy)
        beams = beam(model, images)
        if first:
            one = beam(model, images, 1)
            if any(
                [list(z) for z in g] != b[0]["plan"]
                for g, b in zip(greedy, one, strict=True)
            ):
                raise ValueError("Width one mismatch")
        for j, (base, b) in enumerate(zip(original, beams, strict=True), start + 1):
            if checked(old, oldfiles, j)["predicted"] != base:
                raise ValueError("Historical plan changed")
            name = f"case_{j:03d}.json"
            best = max(range(len(b)), key=lambda k: b[k]["mean"]) if b else None
            record_json(
                out / name,
                {
                    "rank": j,
                    "source": stamp,
                    "old": oldfiles[name],
                    "greedy": base,
                    "beam": b,
                    "pick": best,
                },
            )
            files[name] = digest(out / name)
    finish(out, "first" if first else "all", files)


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
        "old",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

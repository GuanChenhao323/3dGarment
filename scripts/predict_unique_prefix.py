"""Keep the highest-scoring history per flip-preserving prefix at width eight."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import (
    CLOSE,
    END,
    FREE,
    LIMIT,
    NEXT,
    OPEN,
    PAD,
    START,
    VOCAB,
    context,
)
from beam_anonymous import mask
from beam_prefix import choices
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_opening_bits import decode, mask_unused, restore, subset
from predict_part_aux import restore as original
from predict_stitch_program import digest, record_json
from probe_opening_bits import canonical
from seam_fragments import signature
from train_pair_readout import backbone


def prune(scores):
    # All live parents have distinct normalized prefixes by induction. The
    # only equal children come from siblings differing in the high bit.
    # Do not renormalize, pool probability, or overwrite recurrent history.
    left = scores[..., OPEN : OPEN + 2]
    right = scores[..., OPEN + 2 : CLOSE]
    take = right > left
    left.masked_fill_(take, -torch.inf)
    right.masked_fill_(~take, -torch.inf)


@torch.no_grad()
def search(model, x, width=8):
    if model.training or width < 1:
        raise ValueError("Need an inference model and positive width")
    n = len(x)
    z = n * width
    image = model.image(x).repeat_interleave(width, dim=0)
    prev = torch.full((z, 1), START, dtype=torch.long)
    states = torch.zeros(z, 4, dtype=torch.long)
    ended = torch.zeros(z, dtype=torch.bool)
    history = torch.zeros(z, LIMIT, dtype=torch.long)
    logp = torch.full((n, width), -torch.inf)
    logp[:, 0] = 0
    memory = None
    for t in range(LIMIT):
        h, memory = model.forward_plan(
            model.features(image, prev, states[:, None, :3]), memory
        )
        logits = model.next_event(h[:, 0])
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite beam logits")
        prob = logits.log_softmax(-1)
        prob[ended, PAD] = 0
        prob.masked_fill_(~mask(states, ended), -torch.inf)
        scores = logp[:, :, None] + prob.view(n, width, VOCAB)
        prune(scores)
        logp, ix = scores.flatten(1).topk(width, dim=1, sorted=True)
        src = (ix // VOCAB + width * torch.arange(n)[:, None]).flatten()
        action = (ix % VOCAB).flatten()
        # The initial state has fewer legal actions than the beam width.
        action[~torch.isfinite(logp.flatten())] = PAD
        history = history[src]
        history[:, t] = action
        memory = tuple(v.index_select(1, src) for v in memory)
        states = states[src]
        ended = ended[src] | (action == END)
        states[:, 0] += action == NEXT
        states[:, 1] += action >= FREE
        states[action == NEXT, 1] = 0
        states[:, 2] += (action >= OPEN) & (action < CLOSE)
        states[:, 2] -= (action >= CLOSE).long()
        states[:, 3] += action >= CLOSE
        prev = action[:, None]
        if (ended | ~torch.isfinite(logp.flatten())).all():
            break
    result = []
    for i in range(n):
        paths = []
        for j in range(width):
            pos = i * width + j
            if not ended[pos] or not torch.isfinite(logp[i, j]):
                continue
            actions = history[pos].tolist()
            actions = actions[: actions.index(END) + 1]
            context(actions)
            paths.append({"actions": actions, "logp": float(logp[i, j])})
        if len({tuple(canonical(p["actions"])) for p in paths}) != len(paths):
            raise ValueError("Duplicate beam path")
        result.append(paths)
    return result


def run(features, data, serial, plain, prior, old, fit, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    nets, info = restore(fit, prior, cfg, x, first)
    nets["canonical"].next_event.register_forward_hook(mask_unused)
    part = "first" if first else "all"
    om, before = inputs(old, "all", "predict_opening_bits")
    nets["plain"] = original(prior, cfg, plain, x, False)["plain"]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or info["source"] != digest(plain / "done.json")
        or om["fit"] != digest(fit / "done.json")
        or info["small"]
        or om["paired"] != cfg["paired"]
        or info["small"] != om["small"]
        or len(x) != 500
    ):
        raise ValueError("Wrong control")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **info["helpers"],
                **om["helpers"],
                **signature(
                    (
                        "beam_anonymous",
                        "beam_prefix",
                        "predict_part_aux",
                        "predict_opening_bits",
                    )
                ),
            },
            "small": info["small"],
            "paired": cfg["paired"],
            "old": digest(old / "protocol.json"),
            "fit": digest(fit / "done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "old": digest(old / part / "done.json")},
    )
    files = {}
    n = 8 if first else 500
    for start in range(0, n, 8):
        block = x[start : start + 8]
        beams = {m: search(net, block, 8) for m, net in nets.items()}
        for j in range(len(block)):
            i = start + j + 1
            f = out / f"case_{i:03d}.json"
            b = checked(old, before, i)
            if decode(beams["canonical"][j], "canonical") != b["canonical"]:
                raise ValueError("Failed Canonical replay")
            record_json(
                f,
                {
                    "source": stamp,
                    "rank": i,
                    "input": before[f.name],
                    **{
                        m: (
                            subset({"beam": v[j], "picks": choices(v[j])})
                            if m == "plain"
                            else decode(v[j], m)
                        )
                        for m, v in beams.items()
                    },
                },
            )
            files[f.name] = digest(f)
        if len(files) % 80 == 0:
            print(len(files), flush=True)
    if len(files) != n:
        raise ValueError("Missing cases")
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "prior", "old", "fit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

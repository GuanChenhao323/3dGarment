"""Choose optional panel triples from image logits before generating anonymous seams."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import MAX_LIVE
from balance_panel_quotas import status
from compare_vertex_transfer import inputs
from decode_planned_stitches import predict
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_joint_assignment import infer
from predict_joint_assignment import load as assignment
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_aligned_quotas import MODES, load
from train_panel_counts import extract
from train_planned_stitches import ARMS
from train_planned_stitches import load as decoders


def choose(vocab, logits, limit=MAX_LIVE):
    """Each slot can be absent. Maximize conditional slot likelihood before final filters."""
    z = np.asarray(logits, dtype=float)
    if z.shape != (sum(map(len, vocab)),) or not np.isfinite(z).all():
        raise ValueError("Invalid logits")
    live = np.arange(limit + 1)
    score = np.full(limit + 1, -np.inf)
    score[0] = 0
    trail = []
    raw = []
    pos = 0
    for slot in vocab:
        if list(slot[0]) != [0, 0, 0]:
            raise ValueError("Missing skip")
        values = z[pos : pos + len(slot)]
        pos += len(slot)
        raw.append(int(values.argmax()))
        u = np.asarray(slot, dtype=int)
        prev = live[:, None] - (u[:, 0] - u[:, 1])
        allowed = np.where((prev >= 0) & (prev <= limit), prev, limit + 1)
        choices = np.append(score, -np.inf)[allowed] + values
        j = choices.argmax(1)
        score = choices[live, j]
        trail.append((j, prev[live, j]))
    path = []
    h = 0
    for idx, p in reversed(trail):
        path.append(int(idx[h]))
        h = p[h]
    if h != 0:
        raise ValueError("Bad traceback")
    return raw, path[::-1], float(score[0])


def collapse(vocab, ids):
    return [list(s[i]) for s, i in zip(vocab, ids, strict=True) if i]


def batch(x, ids, models, nets, match):
    out = [{} for _ in ids]
    images = []
    plans = []
    for mode in MODES:
        net, vocab = models[mode]
        scores = net.net(x[[i - 1 for i in ids]]).numpy()
        for i, z, row in zip(ids, scores, out, strict=True):
            raw, balanced, _ = choose(vocab, z)
            if status(collapse(vocab, raw)) == "ok" and raw != balanced:
                raise ValueError("Feasible maximum lost")
            for k, path in ((mode + "_raw", raw), (mode, balanced)):
                p = collapse(vocab, path)
                if k == mode and status(p) not in ("ok", "length", "empty"):
                    raise ValueError("Invalid balance")
                v = {"status": status(p), "plan": p, "slots": path}
                if v["status"] == "ok":
                    if k == mode and path == raw:
                        v = row[mode + "_raw"]
                    else:
                        v["idx"] = len(images)
                        images.append(i - 1)
                        plans.append(p)
                row[k] = v
    if images:
        features = x[images]
        for a in ARMS:
            actions = [r["actions"] for r in predict(nets[a], features, plans, False)]
            joint = infer(match, features, actions)
            for row in out:
                for v in row.values():
                    if "idx" not in v:
                        continue
                    j = v["idx"]
                    seq = {"original": actions[j], "joint": joint[j]["joint"]}
                    if any(
                        extract(t) != list(map(tuple, v["plan"])) for t in seq.values()
                    ):
                        raise ValueError("Wrong plan")
                    v[a] = seq
        for row in out:
            for v in row.values():
                v.pop("idx", None)
    return out


@torch.no_grad()
def run(features, data, serial, plain, fit, prior, matching, decoded, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    match, x, cfg = assignment(features, data, serial, plain, matching, False)
    models = load(fit, data, plain, cfg, x, False)
    nets = decoders(prior, plain, data, cfg, x, False)
    dm, df = inputs(decoded, "all", "decode_quota_transitions")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and dm["paired"] == cfg["paired"]
        and dm["weights"] == digest(prior / "all/done.json")
        and len(x) == 500
    ):
        raise ValueError("Study mismatch")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "train_aligned_quotas",
                    "balance_panel_quotas",
                    "train_panel_counts",
                    "train_planned_stitches",
                    "decode_planned_stitches",
                    "predict_joint_assignment",
                    "train_joint_assignment",
                    "train_pair_readout",
                    "draw_port_stream",
                    "anonymous_pattern",
                )
            ),
            "paired": cfg["paired"],
            "fit": digest(fit / "all/done.json"),
            "matching": digest(matching / "done.json"),
            "parent": digest(decoded / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "decode_aligned_quotas")[1]
    files = {}
    for start in range(113, 121 if first else 501, 8):
        ids = list(range(start, min(start + 8, 501)))
        for i, item in zip(ids, batch(x, ids, models, nets, match), strict=True):
            name = f"case_{i:03d}.json"
            old = checked(decoded, df, i)
            for k in ("serial", "balanced"):
                item[k] = old["plans"][k]
            r = {"rank": i, "source": stamp, "input": df[name], "plans": item}
            if pilot and i <= 120 and checked(out, pilot, i) != r:
                raise ValueError("Changed pilot")
            record_json(out / name, r)
            files[name] = digest(out / name)
        if start % 64 == 49:
            print(start, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "fit",
        "prior",
        "matching",
        "decoded",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

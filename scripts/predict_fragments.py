"""Seal two ranked structural pools and their independent drawings before validation grading."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import PAD, START
from fragment_pool import library, proposals, witness
from predict_anonymous import models_and_data, reconstruct, trajectory
from predict_stitch_program import digest, read, record_json
from score_stitch_program import ERRORS, parse_output
from seam_fragments import seal
from torch.nn import functional as F

from sewable.gen.stitch_program import compact


@torch.no_grad()
def scores(model, x, paths):
    if len(x) != 1 or model.training:
        raise ValueError("Expected one image")
    padded = torch.nn.utils.rnn.pad_sequence(
        [trajectory(list(path)) for path in paths], batch_first=True
    )
    t = padded[:, :, 0]
    z = model.image(x).expand(len(paths), -1)
    h, _ = model.forward_plan(
        model.features(z, F.pad(t[:, :-1], (1, 0), value=START), padded[:, :, 1:4])
    )
    logp = model.next_event(h).log_softmax(-1).gather(2, t[:, :, None]).squeeze(-1)
    if not torch.isfinite(logp).all():
        raise ValueError("Nonfinite score")
    return logp.masked_fill(t == PAD, 0).sum(1).tolist()


@torch.no_grad()
def render(models, x, raw, rank):
    actions = list(raw)
    t = trajectory(actions)[None]
    lengths = torch.tensor([len(actions)])
    res = {a: m(x, t, lengths) for a, m in models.items()}
    _, kinds, v, _ = res["program"]
    g, codes = reconstruct(
        actions,
        kinds[0].numpy(),
        v[0].numpy(),
        {a: r[3][0].numpy() for a, r in res.items()},
    )
    row = {"rank": rank, "status": "ok", "geometry": g}
    try:
        parse_output(compact(g), "geometry")
    except ERRORS as e:
        row.update(status="generation_rejected", reason=str(e))
    return {"draw": row, "rules": {"rank": rank, "status": row["status"], **codes}}


def choose(sums, paths, ids, mean):
    return max(ids, key=lambda i: sums[i] / (len(paths[i]) if mean else 1))


def predict(models, x, rank, rows, known, order):
    whole, mixed = proposals(rows, known, order)
    choices = {"whole": whole, "mixed": mixed}
    paths = list(dict.fromkeys(t for t, _ in whole + mixed))
    ids = {t: j for j, t in enumerate(paths)}
    src = {t: info for t, info in whole + mixed}
    for t in paths:
        if witness(rows, order, src[t]) != t:
            raise ValueError("Donor mismatch")
    logp = scores(models["program"], x, paths)
    output = {
        "rank": rank,
        "paths": [list(t) for t in paths],
        "sources": [list(src[t]) for t in paths],
        "sums": logp,
    }
    for mode, pool in choices.items():
        ix = [ids[t] for t, _ in pool]
        avg = choose(logp, paths, ix, True)
        output[mode] = {
            "ids": ix,
            "mean": avg,
            "sum": choose(logp, paths, ix, False),
            **render(models, x, paths[avg], rank),
        }
    return output


def run(features, data, fit, plan, serial, out):
    order, _ = seal(
        out,
        features,
        data,
        fit,
        plan,
        Path(__file__),
        (
            "fragment_pool",
            "predict_anonymous",
            "anonymous_model",
            "score_stitch_program",
        ),
    )
    models, x, proofs = models_and_data(features, data, serial)
    rows, known = library(data)
    if order.shape != (len(x), len(rows)):
        raise ValueError("Mismatched cohort")
    record_json(
        out / "prediction.json",
        {
            "source": digest(out / "protocol.json"),
            "models": proofs,
            "serial": digest(serial / "protocol.json"),
        },
    )
    files = {}
    for i, ids in enumerate(order, 1):
        path = out / f"case_{i:03d}.json"
        if not path.exists():
            record_json(path, predict(models, x[i - 1 : i], i, rows, known, ids))
        if read(path)["rank"] != i:
            raise ValueError("Changed prediction")
        files[path.name] = digest(path)
        if i % 25 == 0:
            print(i, flush=True)
    record_json(
        out / "done.json", {"files": files, "source": digest(out / "prediction.json")}
    )
    print("sealed", len(x), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "fit", "plan", "serial", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))

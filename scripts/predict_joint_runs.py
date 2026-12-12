"""Seal matched action beams before reference lookup, retaining the input drawing."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import LIMIT, START
from predict_anonymous import trajectory
from predict_free_runs import expand_runs, extract, reduce_runs
from predict_serial_plain import render
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch.nn import functional as F
from train_joint_runs import CLASSES, MODES, CountModel, helpers
from train_pair_readout import backbone

WIDTH = 8


@torch.no_grad()
def beam(net, x, minimum, space, width=WIDTH):
    if len(x) != len(minimum) or space < 0 or width < 1:
        raise ValueError("Invalid input")
    history = [()]
    logp = torch.zeros(1)
    previous = torch.zeros((1, 1), dtype=torch.long)
    used = torch.zeros(1, dtype=torch.long)
    h = None
    options = torch.arange(1, CLASSES + 1)
    for state, lo in zip(x, minimum, strict=True):
        logits, mem = net(state.expand(len(history), 1, -1), previous, h)
        delta = options - lo
        limit = used[:, None] + delta
        scores = logp[:, None] + logits[:, 0].log_softmax(-1)
        scores = scores.masked_fill((delta < 0) | (limit > space), -torch.inf).flatten()
        order = torch.argsort(scores, descending=True, stable=True)[:width]
        keep = order[torch.isfinite(scores[order])]
        if not len(keep):
            raise ValueError("No legal beam")
        parent = keep // CLASSES
        choices = keep % CLASSES + 1
        history = [
            history[j] + (v,)
            for j, v in zip(parent.tolist(), choices.tolist(), strict=True)
        ]
        previous = choices[:, None]
        logp = scores[keep]
        used = limit.flatten()[keep]
        h = mem[:, parent].contiguous()
    return history


def proposals(net, record, original):
    skeleton = record["seq"]
    base, _, minimum = reduce_runs(skeleton)
    if skeleton != base:
        raise ValueError("Noncanonical free runs")
    runs = beam(net, record["image"], minimum, LIMIT - len(base))
    seqs = [expand_runs(base, r) for r in runs]
    if original not in seqs:
        seqs = seqs[: WIDTH - 1] + [original]
    if len({tuple(s) for s in seqs}) != len(seqs) or any(
        reduce_runs(s)[0] != base for s in seqs
    ):
        raise ValueError("Duplicate or altered sewing episodes")
    return seqs


@torch.no_grad()
def scores(net, x, seqs):
    seq = torch.nn.utils.rnn.pad_sequence(
        [trajectory(s) for s in seqs], batch_first=True
    )
    t = seq[:, :, 0]
    prev = F.pad(t[:, :-1], (1, 0), value=START)
    feat = net.image(x).expand(len(seq), -1)
    h, _ = net.forward_plan(net.features(feat, prev, seq[:, :, 1:4]))
    logits = net.next_event(h).log_softmax(-1)
    lp = logits.gather(2, t.unsqueeze(-1)).squeeze(-1)
    lp = lp.masked_fill(t == 0, 0).sum(1)
    if not torch.isfinite(lp).all():
        raise ValueError("Invalid selector")
    return lp.tolist()


def case(rank, d, path, row, net, x, heads):
    if d["rank"] != rank:
        raise ValueError("Unpaired drawing")
    result = {"rank": rank, "drawings": [d], "beams": {}, "best": {}, "logp": []}
    if d["status"] != "ok":
        return result
    raw = path["actions"]
    pool = [raw]
    for m in MODES:
        ids = []
        for s in proposals(heads[m], row, raw):
            if s not in pool:
                pool.append(s)
                result["drawings"].append(
                    render(net, x, {"status": "ok", "actions": s}, rank)
                )
            ids.append(pool.index(s))
        result["beams"][m] = ids
    result["actions"] = pool
    result["logp"] = scores(net, x, pool)
    for m in MODES:
        result["best"][m] = max(result["beams"][m], key=result["logp"].__getitem__)
    return result


def run(features, data, serial, plain, pred, fit, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    saved = read(pred / "sealed.json")
    training = read(fit / "protocol.json")
    if (
        training["training"] != cfg
        or training["helpers"] != helpers()
        or training["source"] != digest(plain / "done.json")
        or saved["fit"] != training["source"]
        or saved["paired"] != cfg["paired"]
        or any(
            digest(pred / k) != saved["files"][k] for k in ("paths.json", "draw.json")
        )
    ):
        raise ValueError("Different input")
    heads = {}
    for m in MODES:
        proof = read(fit / (m + ".json"))
        ck = fit / (m + ".pt")
        if (
            proof["source"] != digest(fit / "protocol.json")
            or proof["mode"] != m
            or proof["weights"] != digest(ck)
            or len(proof["history"]) != len(cfg["orders"])
        ):
            raise ValueError("Checkpoint mismatch")
        model = CountModel(m)
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        heads[m] = model.eval()
    paths = read(pred / "paths.json")
    drawings = read(pred / "draw.json")
    if paths != net.propose(x, True) or len(drawings) != len(x):
        raise ValueError("Different baseline")
    ok = [i for i, d in enumerate(drawings) if d["status"] == "ok"]
    records = (
        dict(
            zip(ok, extract(net, x[ok], [paths[i]["actions"] for i in ok]), strict=True)
        )
        if ok
        else {}
    )
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(pred / "sealed.json"),
            "fit": [digest(fit / (m + ".json")) for m in MODES],
            "width": WIDTH,
            "helpers": signature(
                (
                    "predict_free_runs",
                    "predict_serial_plain",
                    "predict_anonymous",
                    "train_joint_runs",
                    "anonymous_pattern",
                    "score_stitch_program",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(8 if first else len(x)):
        path = out / f"case_{i+1:03d}.json"
        if not path.exists():
            r = case(
                i + 1, drawings[i], paths[i], records.get(i), net, x[i : i + 1], heads
            )
            r["source"] = stamp
            record_json(path, r)
        v = read(path)
        if (
            v["rank"] != i + 1
            or v["source"] != stamp
            or v["drawings"][0] != drawings[i]
        ):
            raise ValueError("Output mismatch")
        files[path.name] = digest(path)
        if (i + 1) % 50 == 0:
            print("sealed", i + 1, flush=True)
    record_json(
        out / ("first.json" if first else "done.json"),
        {"source": stamp, "files": files},
    )
    print("complete", len(files), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "pred", "fit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

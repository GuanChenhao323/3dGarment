"""Give half the token loss to choosing a boundary action family."""

import argparse
from pathlib import Path

import torch
from anonymous_pattern import CLOSE, OPEN, PAD
from beam_anonymous import search
from beam_prefix import choices
from direct_gather_mode import finish
from predict_part_aux import restore, verify_weights
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from torch import nn
from train_anonymous import SEED, batches
from train_joint_assignment import nll
from train_pair_readout import backbone
from train_port_stream import Plan
from train_position_stream import prepare, sources
from train_remaining_counts import order_hash


def family(logits, y):
    # Retain PAD and START in the normalizer as in the reference objective.
    pooled = torch.cat(
        (
            logits[..., :OPEN],
            logits[..., OPEN:CLOSE].logsumexp(-1, keepdim=True),
            logits[..., CLOSE:].logsumexp(-1, keepdim=True),
        ),
        dim=-1,
    )
    labels = torch.where(y >= CLOSE, OPEN + 1, y.clamp_max(OPEN))
    return nll(pooled, labels)


def train(m, x, records, offsets, orders, out):
    src = digest(out / "protocol.json")
    ck = out / (m + ".pt")
    proof = out / (m + ".json")
    if proof.exists():
        prev = read(proof)
        if (
            prev["source"] != src
            or prev["weights"] != digest(ck)
            or len(prev["history"]) != len(orders)
            or prev["mode"] != m
        ):
            raise ValueError("Incomplete model")
        return
    torch.manual_seed(SEED)
    net = Plan(x.size(1)).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, len(orders), eta_min=0.0003)
    history = []
    for epoch, ref in enumerate(orders):
        chunks = batches(offsets, epoch)
        if order_hash(chunks) != ref:
            raise ValueError("Changed training order")
        running = n = 0
        for idx in chunks:
            examples = [records[i] for i in idx]
            rows = nn.utils.rnn.pad_sequence(examples, batch_first=True).to(x.device)
            opt.zero_grad(set_to_none=True)
            logits = net(x[idx], rows, None)
            y = rows[:, :, 0]
            target = y.masked_fill(y == PAD, -1)
            loss = nll(logits, target)
            if m == "family":
                loss = 0.5 * (loss + family(logits, target))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            count = sum(map(len, examples))
            running += float(loss.detach()) * count
            n += count
        if n != offsets[-1]:
            raise ValueError("Missing event")
        sched.step()
        history.append({"loss": running / n, "events": n, "epoch": epoch + 1})
        print(m, epoch + 1, n, round(running / n, 6), flush=True)
    torch.save(net.cpu().state_dict(), ck)
    record_json(
        proof,
        {
            "mode": m,
            "source": src,
            "history": history,
            "weights": digest(ck),
            "parameters": sum(p.numel() for p in net.parameters()),
        },
    )


def run(features, data, serial, plain, prior, out, small, cuda):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    _, x, cfg = backbone(features, data, serial, plain, "train")
    offsets, blocks = prepare(data, small)
    orders = (
        cfg["orders"]
        if not small
        else [order_hash(batches(offsets, i)) for i in range(2)]
    )
    base = restore(prior, cfg, plain, x, small)["plain"]
    info = read(prior / "protocol.json")
    if info["orders"] != orders or info["small"] != small or info["seed"] != SEED:
        raise ValueError("Budget mismatch")
    if cuda:
        x = x.cuda()
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **sources(),
                **signature(
                    (
                        "predict_part_aux",
                        "train_part_aux",
                        "beam_anonymous",
                        "beam_prefix",
                        "direct_gather_mode",
                    )
                ),
            },
            "source": digest(plain / "done.json"),
            "prior": digest(prior / "done.json"),
            "orders": orders,
            "small": small,
            "n": len(offsets) - 1,
            "paired": cfg["paired"],
            "seed": SEED,
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name() if cuda else "cpu",
            "family_weight": 0.5,
        },
    )
    files = {}
    for m in ("plain", "family") if small else ("family",):
        train(m, x, blocks["dense"], offsets, orders, out)
        files[m] = digest(out / (m + ".json"))
        if m == "plain":
            check = Plan(x.size(1))
            check.load_state_dict(
                torch.load(out / "plain.pt", weights_only=True, map_location="cpu")
            )
            verify_weights(check, base)
            print("identical control", flush=True)
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    _, val, _ = backbone(features, data, serial, plain, "val")
    net = Plan(val.size(1))
    net.load_state_dict(
        torch.load(out / "family.pt", weights_only=True, map_location="cpu")
    )
    net.eval()
    stamp = digest(out / "protocol.json")
    for n in [8] if small else [8, 500]:
        files = {}
        for start in range(0, n, 8):
            for i, beam in enumerate(search(net, val[start : start + 8], 8), start + 1):
                f = out / f"case_{i:03d}.json"
                record_json(
                    f,
                    {
                        "source": stamp,
                        "rank": i,
                        "fit": digest(out / "done.json"),
                        "beam": beam,
                        "picks": choices(beam),
                    },
                )
                files[f.name] = digest(f)
        if len(files) != n:
            raise ValueError("Missing cases")
        finish(out, "first" if n == 8 else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "prior", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--cuda", action="store_true")
    run(**vars(ap.parse_args()))

"""Fit a role-only metric on precisely the same anchor rows as interval training."""

import argparse
from pathlib import Path

import numpy as np
import torch
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from train_interval_neighbors import SEED, Metric, batches, pairs, parameters, protocol
from train_pair_readout import backbone

SPEC = Path("docs/interval-matched.md")


def run(features, data, serial, plain, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    src = root / "interval_metric"
    p = src / "records.npy"
    part = "first" if first else "all"
    source = src / part / "done.json"
    m = read(source)
    if {**protocol(root, data, cfg), "records": digest(p)} != read(
        src / "protocol.json"
    ) or m["source"] != digest(src / "protocol.json"):
        raise ValueError("Different training inputs")
    folder = root / "interval_matched" / part
    if not first and read(folder.parent / "first/done.json")["code"] != digest(
        Path(__file__)
    ):
        raise ValueError("Missing pilot")
    folder.mkdir(parents=True, exist_ok=True)
    t = np.load(p, allow_pickle=False)
    t = t[t[:, 1] < m["n"]]
    original = m["fits"]["joint"]
    torch.manual_seed(SEED)
    net = Metric(x.size(1), len(read(root / "typed_fit/all/done.json")["bank"]))
    if parameters(net) != original["initial"]:
        raise ValueError("Initial mismatch")
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(original["history"]), eta_min=0.0003
    )
    obs = torch.from_numpy(t)
    history = []
    for epoch, (count, _) in enumerate(original["history"]):
        used = 0
        total = 0.0
        for ids in batches(t, SEED + epoch):
            valid = ids >= 0
            u = obs[ids.clamp_min(0)]
            available, role = pairs(u[:, :, 2:], valid, "role")
            _, joint = pairs(u[:, :, 2:], valid, "joint")
            rows = joint.any(-1)
            if not rows.any():
                continue
            opt.zero_grad(set_to_none=True)
            z = net(x[u[:, :, 1].long()], u[:, :, 0].long())
            scores = (
                ((z @ z.transpose(1, 2)) * 10)
                .masked_fill(~available, -1e5)
                .log_softmax(-1)
            )
            loss = (-(role * scores).sum(-1) / role.sum(-1).clamp_min(1))[rows].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * int(rows.sum())
            used += int(rows.sum())
        if used != count:
            raise ValueError("Changed anchors")
        sched.step()
        history.append([used, total / used])
        print(epoch + 1, used, total / used, flush=True)
    f = folder / "matched.pt"
    with f.open("xb") as stream:
        torch.save(net.state_dict(), stream)
    record_json(
        folder / "done.json",
        {
            "history": history,
            "code": digest(Path(__file__)),
            "weights": digest(f),
            "source": digest(source),
            "plan": digest(SPEC),
        },
    )
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

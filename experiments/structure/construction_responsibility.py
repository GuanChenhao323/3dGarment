"""Training-only posterior attribution for S419, without dropout."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json

from experiments.structure import train_construction_mixture as train

reg = train.reg
mix = train.loss
STUDY = "construction_responsibility"
SPEC = Path("docs/construction-responsibility.md")


def evidence(logp, typed, structural, parent, n, panel):
    flat = mix.pool(logp.flatten(0, 1), parent, n).reshape(2, len(typed), n)
    structural_odds = (flat[1] - flat[0]).gather(1, structural)
    total = (logp[1] - logp[0]).gather(1, typed)
    if not torch.allclose(
        total[:, panel], structural_odds[:, panel], rtol=0, atol=1e-9
    ):
        raise ValueError("Unexpected refinement of panel masks")
    return torch.stack(
        (
            structural_odds[:, panel].sum(1),
            structural_odds[:, ~panel].sum(1),
            (total - structural_odds).sum(1),
        ),
        1,
    )


def summarize(parts, arm, epoch, labels):
    if labels == "structure":
        parts = parts.clone()
        parts[:, 2] = 0
    odds = parts.sum(1)
    post = odds.sigmoid()
    if not torch.isfinite(parts).all():
        raise ValueError("Nonfinite attribution")
    n = len(post)
    plus = float(post.sum())
    lo = int((post <= 0.05).sum())
    hi = int((post >= 0.95).sum())
    return {
        "arm": arm,
        "epoch": epoch,
        "labels": labels,
        "n": n,
        "plus": int((post > 0.5).sum()),
        "ties": int((odds == 0).sum()),
        "low": lo,
        "high": hi,
        "mass_milli": round(plus * 1000),
        **{
            k + "_milli": round(1000 * float(t.mean()))
            for k, t in zip(
                ("mask", "link", "command", "total"), (*parts.T, odds), strict=True
            )
        },
        "one_sided": int(min(plus, n - plus) < 0.01 * n),
        "weak": int(min(plus, n - plus) > 0.40 * n and (lo + hi) < 0.1 * n),
    }


def publish(path, rows, published):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = buf.getvalue()
    if not path.exists() and not published:
        with path.open("x", encoding="ascii", newline="") as f:
            f.write(data)
    if path.read_text(encoding="ascii") != data or (
        published and (Path("reports") / path.name).read_text(encoding="ascii") != data
    ):
        raise ValueError("Table drift")
    print(data, flush=True)


@torch.no_grad()
def run(
    features, data, serial, plain, paired, root, tower, cells, first, arm, published
):
    reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = reg.backbone(features, data, serial, plain, "train")
    source = root / train.STUDY
    if train.stamp(root, features, tower, cells, cfg) != read(source / "protocol.json"):
        raise ValueError("Training provenance drift")
    path = source / ("first" if first else "all")
    ref = read(root / train.height.STUDY / path.name / "done.json")
    target = root / STUDY / path.name
    target.mkdir(exist_ok=True, parents=True)
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "protocol": digest(source / "protocol.json"),
        "arm": arm,
    }
    filename = arm + "_done.json"
    if not first:
        pilot = read(target.parent / "first" / filename)
        if pilot["tag"] != tag or pilot["n"] != 128:
            raise ValueError("Missing pilot")
    n = 128 if first else 10000
    hist = root / "regional_fit" / path.name
    m = read(hist / "done.json")
    keys, vocab, y, offsets = reg.train_rows(data, paired, cfg, n)
    x, state = reg.visual(features, tower, cells, "train", n)
    if any(
        digest(hist / (k + ".npy")) != ref["state"][k]
        or not np.array_equal(np.load(hist / (k + ".npy"), allow_pickle=False), v)
        for k, v in state.items()
    ):
        raise ValueError("Image drift")
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Declaration drift")
    with np.load(data / "shapes.npz", allow_pickle=False) as s:
        bank, width, parent, labels, stats = reg.refine(
            keys,
            vocab,
            y,
            offsets,
            s["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    if (
        reg.compact([keys, vocab, bank])
        != reg.compact([m["keys"], m["vocab"], m["bank"]])
        or width != m["width"]
        or stats != m["stats"]
        or parent.tolist() != m["parent"]
        or not torch.equal(parent[labels["typed"]], y)
    ):
        raise ValueError("Refinement drift")
    net = mix.extend(
        train.prior.controls.make(width, ref["bands"]), mix.initial(keys, vocab, parent)
    ).eval()
    panel = torch.tensor([len(k) == 1 for k in keys])
    weights = path / (arm + ".pt")
    saved = read(path / (arm + ".json"))
    steps = 2 if first else 18
    if (
        saved["initial"] != reg.parameters(net)
        or digest(weights) != saved["hash"]
        or len(saved["loss"]) != steps
        or saved["source"] != tag["protocol"]
    ):
        raise ValueError("Training drift")
    detail = {}
    rows = []
    for epoch in (0, steps):
        if epoch:
            net.load_state_dict(
                torch.load(weights, map_location="cpu", weights_only=True)
            )
        parts = []
        for idx in torch.arange(n).split(96):
            p = mix.distributions(
                net.net(x[idx]).double(), net.contrast.double(), net.group, len(keys)
            )
            parts.append(
                evidence(p, labels["typed"][idx], y[idx], parent, len(bank), panel)
            )
        values = torch.cat(parts)
        detail[str(epoch)] = torch.round(1e6 * values).long().tolist()
        for level in ("structure", "typed") if arm == "shared" else ("structure",):
            rows.append(summarize(values, arm, epoch, level))
    file = target / (arm + "_odds.json")
    if not published:
        record_json(file, detail)
    if read(file) != detail:
        raise ValueError("Odds drift")
    table = target / ("construction_responsibility_" + arm + ".csv")
    publish(table, rows, published)
    receipt = {
        "tag": tag,
        "n": n,
        "weights": saved["hash"],
        "odds": digest(file),
        "table": digest(table),
        "train": cfg["paired"],
    }
    if not published:
        record_json(target / filename, receipt)
    if read(target / filename) != receipt:
        raise ValueError("Receipt drift")
    print(arm, path.name, digest(target / filename), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in train.height.ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("arm", choices=("shared", "structure"))
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

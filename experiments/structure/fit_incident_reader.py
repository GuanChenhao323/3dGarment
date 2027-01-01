"""Select a structure-only seam reader on whole unseen training graph groups."""

import argparse
import csv
import io
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from cluster_plan_rules import cluster
from fit_stitch_address_table import config
from predict_stitch_program import digest, record_json
from probe_mate_length import curve
from stitch_topology import structure

from experiments.structure import incident_reader as model
from experiments.structure.fit_heldout_height import save
from experiments.structure.fit_reflection import PAIRED
from sewable.gen.train import target_of

SPEC = Path("docs/incident-reader.md")
STUDY = "incident_context_fit"
KEYS = ("role", "full", "kind", "correct", "passes", "wrong_side", "size")


def labels(obj):
    panels = {p["name"]: p for p in obj["panels"]}
    rows = []
    for (a, b, _), op in zip(obj["stitches"], obj["relations"], strict=True):
        if not op:
            rows.append([0, 0, 0])
        else:
            k, side, v = op
            t, i = (a, b)[1 - side]
            rows.append(
                [
                    {"ease": 1, "gather": 3}[k] + side,
                    v,
                    float(curve(panels[t], i).length()),
                ]
            )
    return np.asarray(rows, dtype=np.float64)


def examples(paired, n):
    xs, ys, groups, ends = [], [], [], [0]
    for item in islice(records(paired / "program.train.jsonl"), n):
        if item["split"] != "train":
            raise ValueError("Wrong source")
        obj = json.loads(target_of(item))
        graph = structure(obj)
        groups.append(model.signature(*graph))
        xs.append(model.features(*graph))
        ys.append(labels(obj))
        if len(xs[-1]) != len(ys[-1]) or not len(xs[-1]):
            raise ValueError("Wrong labels")
        ends.append(ends[-1] + len(xs[-1]))
    if len(xs) != n or (n == 10000 and ends[-1] != 301662):
        raise ValueError("Wrong training count")
    return (
        torch.from_numpy(np.concatenate(xs)),
        torch.from_numpy(np.concatenate(ys)),
        groups,
        np.array(ends),
    )


def fit(arm, x, y, training, mu, sd, epochs):
    torch.manual_seed(model.SEED)
    net = model.Reader()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    train = model.normalize(x[training], mu, sd, arm)
    truth = y[training]
    losses = []
    for e in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(train)).split(2048):
            opt.zero_grad(set_to_none=True)
            loss = net.loss(train[idx], truth[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        losses.append(total / len(train))
        if not np.isfinite(losses[-1]):
            raise ValueError("Non-finite loss")
        print(arm, e + 1, round(losses[-1], 6), flush=True)
    return net.eval(), losses


def verify(values, y):
    role, amount = values.T
    c, v, span = y.T
    kind = (c + 1) // 2 == (role + 1) // 2
    good = c == role
    ok = good & ((c == 0) | ((v - amount).abs() * span <= 3 * (v + (c <= 2).double())))
    return [
        int(good.all()),
        int(ok.all()),
        int(kind.all()),
        int(good.sum()),
        int(ok.sum()),
        int((kind & ~good).sum()),
        len(y),
    ]


def tables(rows):
    scores = []
    pairs = []
    for arm in model.ARMS:
        scores.append(
            {
                "arm": arm,
                "n": len(rows),
                "groups": len({r["group"] for r in rows}),
                **{k: sum(r[arm][i] for r in rows) for i, k in enumerate(KEYS)},
            }
        )
    delta = [[r["incident"][i] - r["pair"][i] for i in range(len(KEYS))] for r in rows]
    ci = cluster([r["group"] for r in rows], delta)
    for k, d, u in zip(KEYS, zip(*delta, strict=True), ci, strict=True):
        pairs.append(
            {
                "metric": k,
                "up": sum(v > 0 for v in d),
                "down": sum(v < 0 for v in d),
                **{j: u[j] for j in ("delta_ppm", "lo_ppm", "hi_ppm")},
            }
        )
    a, b = scores
    gain = [b[k] - a[k] for k in ("role", "full")]
    chosen = "incident" if min(gain) >= 0 and max(gain) > 0 else "pair"
    return chosen, {"incident_fit_scores.csv": scores, "incident_fit_pairs.csv": pairs}


def save_tables(out, tables, published):
    for name, rows in tables.items():
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        save(out / name, lambda f, v=buf: f.write(v.getvalue().encode()))
        if published and (Path("reports") / name).read_text() != buf.getvalue():
            raise ValueError("Aggregate mismatch")


def run(root, paired, full, published, refit):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(paired / "paired.json") != PAIRED or not root.resolve().is_relative_to(
        (Path.home() / "sim_outputs").resolve()
    ):
        raise ValueError("Wrong study")
    path = root / STUDY
    name = "refit" if refit else ("all" if full else "first")
    out = path / name
    if (full and not (path / "first/done.json").exists()) or (
        refit and not (path / "all/done.json").exists()
    ):
        raise ValueError("Missing preceding fit")
    if published and not (out / "done.json").exists():
        raise ValueError("No record")
    out.mkdir(exist_ok=True, parents=True)
    tag = {
        "code": digest(Path(__file__)),
        "features": digest(Path(model.__file__)),
        "spec": digest(SPEC),
        "training": config(paired),
    }
    record_json(path / "protocol.json", tag)
    n, epochs = (10000, 12) if full or refit else (128, 2)
    x, y, groups, ends = examples(paired, n)
    held = np.array([not refit and int(k, 16) % 5 == 0 for k in groups])
    mask = torch.from_numpy(np.repeat(held, np.diff(ends)))
    train = torch.where(~mask)[0]
    mu = x[train].log1p().mean((0, 1))
    sd = x[train].log1p().std((0, 1)).clamp_min(0.05)
    print("split", n, held.sum(), len(train), len(set(groups)), flush=True)
    rows = [{"rank": int(i + 1), "group": groups[i]} for i in np.flatnonzero(held)]
    record_json(
        out / "split.json",
        {"groups": groups, "held": held.tolist(), "ends": ends.tolist()},
    )
    info = {
        "source": digest(path / "protocol.json"),
        "n": n,
        "validation": len(rows),
        "train_seams": len(train),
        "split": digest(out / "split.json"),
    }
    for arm in model.ARMS:
        net, losses = fit(arm, x, y, train, mu, sd, epochs)
        file = out / (arm + ".pt")
        save(
            file,
            lambda f, w=net: torch.save(
                {"weights": w.state_dict(), "mean": mu, "std": sd}, f
            ),
        )
        info[arm] = {"weights": digest(file), "loss": losses}
        if refit:
            continue
        batch = model.normalize(x[mask], mu, sd, arm)
        pred = torch.cat([net.predict(q) for q in batch.split(2048)])
        save(
            out / (arm + ".npy"),
            lambda f, a=pred: np.save(f, a.numpy(), allow_pickle=False),
        )
        info[arm]["prediction"] = digest(out / (arm + ".npy"))
        j = 0
        for row in rows:
            a, b = ends[row["rank"] - 1 : row["rank"] + 1]
            row[arm] = verify(pred[j : j + b - a], y[a:b])
            j += b - a
        if j != len(pred):
            raise ValueError("Wrong validation count")
    if not refit:
        chosen, t = tables(rows)
        save_tables(out, t, published and full)
        record_json(out / "cases.json", rows)
        info.update(chosen=chosen, cases=digest(out / "cases.json"))
    record_json(out / "done.json", info)
    print(STUDY, name, digest(out / "done.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("paired", type=Path)
    for k in ("full", "published", "refit"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))

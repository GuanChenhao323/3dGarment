"""Choose a gather magnitude from frozen predictions before any reference is loaded."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from compare_visible_repairs import pair
from free_pair_readout import project
from metric_policy_factorial import restrict
from predict_anonymous import trajectory
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from train_gather_distribution import grid, network, provenance
from train_pair_readout import addresses, backbone, encode, inputs

from sewable.gen.stitch_program import compact, expand

METHODS = ("median", "band")


def decisions(prob, ratios, receiver):
    if (
        not np.isfinite(receiver)
        or receiver < 0
        or prob.shape != ratios.shape
        or (prob < 0).any()
        or abs(prob.sum() - 1) > 1e-6
        or not np.isfinite(prob).all()
        or np.any(np.diff(ratios) <= 0)
        or np.any(ratios <= 1)
    ):
        raise ValueError("Invalid distribution")
    med = int(np.searchsorted(np.cumsum(prob), 0.5))
    # If the predicted ratio a is realized, the donor has length a*L.
    # The residual for a true ratio b is then L*abs(a/b-1).
    mask = receiver * np.abs(ratios[:, None] / ratios[None, :] - 1) <= 3.0 + 1e-10
    coverage = mask @ prob
    ids = np.flatnonzero(coverage >= coverage.max() - 1e-12)
    best = int(ids[np.argmin(abs(ids - med))])
    return med, best


@torch.no_grad()
def solve(i, net, head, x, d, path, r):
    if i != d["rank"] or i != r["rank"] or d["status"] != r["status"]:
        raise ValueError("Different design")
    row = {"rank": i, "status": d["status"], "paths": {}, "choices": []}
    if d["status"] != "ok":
        return row
    codes = restrict(r["program"])
    if not any(codes):
        return row
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    tokens = path["actions"]
    h, _, _ = encode(net, x, trajectory(tokens)[None], torch.tensor([len(tokens)]))
    feats = inputs(h[0], addresses(tokens), False)
    if len(codes) != len(feats):
        raise ValueError("Missing seam")
    values = grid()
    plans = {m: list(codes) for m in METHODS}
    for j, op in enumerate(expand(obj, codes)):
        if op[0] != "gather":
            continue
        side = codes[j][1]
        z = feats[j].flip(0) if side else feats[j]
        prob = head(z.flatten()).double().softmax(0).numpy()
        receiver = float(p.edge(tuple(op[2])).length())
        ids = decisions(prob, values, receiver)
        for m, k in zip(METHODS, ids, strict=True):
            plans[m][j] = ["gather", side, float(values[k])]
        row["choices"].append(
            {"index": j, "length": receiver, "ids": ids, "prob": prob.tolist()}
        )
    ops = {
        m: sorted(expand(obj, v), key=lambda t: pair(*t[1:3])) for m, v in plans.items()
    }
    row["paths"] = project(ops, p)
    return row


def run(features, data, serial, plain, pred, rules, fit, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    meta = read(fit / "protocol.json")
    done = read(fit / "done.json")
    src = read(pred / "sealed.json")
    rs = read(rules / "sealed.json")
    if (
        meta["helpers"] != provenance()
        or meta["training"] != cfg
        or meta["grid"] != grid().tolist()
        or meta["data"] != digest(data / "protocol.json")
        or meta["source"] != digest(plain / "done.json")
        or done["source"] != digest(fit / "protocol.json")
        or done["weights"] != digest(fit / "model.pt")
        or len(done["history"]) != len(cfg["orders"])
        or src["fit"] != meta["source"]
        or src["paired"] != cfg["paired"]
        or rs["source"] != digest(pred / "sealed.json")
        or rs["rules"] != digest(rules / "rules.json")
        or any(src["files"][k] != digest(pred / k) for k in ("draw.json", "paths.json"))
    ):
        raise ValueError("Different source")
    head = network()
    head.load_state_dict(
        torch.load(fit / "model.pt", map_location="cpu", weights_only=True)
    )
    head.eval()
    ds = read(pred / "draw.json")
    paths = read(pred / "paths.json")
    rules0 = read(rules / "rules.json")
    if (
        not len(x)
        == len(ds)
        == len(paths)
        == len(rules0)
        == (32 if cfg["pilot"] else 500)
    ):
        raise ValueError("Changed split")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "metric_policy_factorial",
                    "free_pair_readout",
                    "free_boundary_lengths",
                    "run_free_boundary",
                    "train_gather_distribution",
                    "train_pair_readout",
                    "predict_anonymous",
                )
            ),
            "source": digest(rules / "sealed.json"),
            "fit": digest(fit / "done.json"),
            "grid": grid().tolist(),
            "pilot": cfg["pilot"],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    counts = np.zeros(3, dtype=int)
    for i in range(8 if first else len(ds)):
        name = f"case_{i+1:03d}.json"
        dest = out / name
        if not dest.exists():
            item = solve(i + 1, net, head, x[i : i + 1], ds[i], paths[i], rules0[i])
            record_json(dest, json.loads(compact(dict(**item, source=stamp))))
        row = read(dest)
        if row["source"] != stamp or row["rank"] != i + 1:
            raise ValueError("Different outcome")
        files[name] = digest(dest)
        counts += [
            int(bool(row["choices"])),
            len(row["choices"]),
            sum(a["ids"][0] != a["ids"][1] for a in row["choices"]),
        ]
        if (i + 1) % 100 == 0:
            print(i + 1, flush=True)
    record_json(
        out / ("first.json" if first else "done.json"),
        {"source": stamp, "files": files, "counts": counts.tolist()},
    )
    print("complete", len(files), counts.tolist(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "pred", "rules", "fit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

"""Fit a geometry-conditioned blend of two frozen estimates of sewn length."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import oriented_lengths, view_identity
from learn_panel_seam_context import SeamNet, encode, predict
from prepare_recovered_drapes import record_json
from scipy.optimize import minimize
from scipy.special import expit

from sewable.core.constraints import GATHER_MIN


@torch.no_grad()
def candidates(obj, models):
    base, teacher = models
    output = predict(base, obj)
    if not output:
        return output, []
    x = encode(obj)
    s1, _ = base(x)
    s2, v2 = teacher(x)
    p1, p2 = (s.softmax(1).numpy() for s in (s1, s2))
    proposals = []
    for i, (c, stitch) in enumerate(zip(output, obj["stitches"], strict=True)):
        if c[0] != "gather":
            continue
        direction = int(c[1] == stitch[1])
        a, b = stitch[3:5] if direction == 0 else stitch[3:5][::-1]
        k = direction + 3
        old = c[3]
        new = round(max(1 + GATHER_MIN, float(torch.exp(v2[i, k - 1]))), 4)
        if min(a, b) <= 0:
            continue
        d1, d2 = a / old - b, a / new - b
        features = [
            np.log(a / b),
            np.log(b),
            np.log(old),
            np.log(new),
            d1 / 10,
            d2 / 10,
            abs(d1) / 10,
            abs(d2) / 10,
            abs(d1 - d2) / 10,
            p1[i, k],
            p2[i, k],
            p2[i].max() - p2[i, k],
        ]
        proposals.append((i, old, new, features))
    return output, proposals


def collect(paths, models, excluded, limit, training_prefix):
    rows = []
    first, used = set(), set()
    signature = hashlib.sha256()
    prefix = [hashlib.sha256() for _ in paths]
    with ExitStack() as stack:
        streams = [stack.enter_context(p.open("rb")) for p in paths]
        for idx, lines in enumerate(zip(*streams, strict=True)):
            clean = json.loads(lines[0])
            design = clean["design_id"]
            if idx < 16000:
                first.add(design)
                for h, line in zip(prefix, lines, strict=True):
                    h.update(line)
                continue
            if (
                design in first
                or design in used
                or "__default_body__" not in clean["id"]
            ):
                continue
            records = [clean, *(json.loads(v) for v in lines[1:])]
            if (
                any(
                    r["id"] != clean["id"]
                    or r["design_id"] != design
                    or r["split"] != "train"
                    or r["messages"][-1] != clean["messages"][-1]
                    for r in records
                )
                or design in excluded
            ):
                raise ValueError("Invalid or overlapping calibration twins")
            used.add(design)
            for line in lines:
                signature.update(line)
            truth = relations(clean["messages"][-1]["content"][0]["text"])
            clean_lengths = oriented_lengths(json.loads(clean["geometry_text"]))
            for record in records:
                obj = json.loads(record["geometry_text"])
                output, proposals = candidates(obj, models)
                group = []
                for i, old, new, features in proposals:
                    _, left, right, _ = output[i]
                    key = tuple(left), tuple(right)
                    cs = truth.get(pair(*key), [])
                    if len(cs) != 1 or cs[0][0] != "gather" or cs[0][1] != left:
                        continue
                    length, short = clean_lengths[key]
                    factor = cs[0][3]
                    if min(length, short) <= 0:
                        continue
                    group.append(
                        (
                            features,
                            length / old - length / factor,
                            length / new - length / old,
                        )
                    )
                rows.extend((*r, 1 / len(group)) for r in group)
            if len(used) == limit:
                break
    if (
        len(used) != limit
        or excluded & first
        or training_prefix != [h.hexdigest() for h in prefix]
    ):
        raise ValueError("Calibration prefix differs from frozen model training")
    return rows, {
        "calibration_designs": len(used),
        "calibration_sha256": signature.hexdigest(),
        "directed_examples": len(rows),
    }


def fit(rows, conditional):
    features, bias, change, weights = map(np.asarray, zip(*rows, strict=True))
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 0.01)
    x = (features - mean) / scale
    if not conditional:
        x = x[:, :0]
    x = np.column_stack([np.ones(len(x)), x])
    weights = weights / weights.sum()

    def objective(coef):
        gate = expit(x @ coef)
        error = bias + gate * change
        # A 3 mm Huber transition and equal total weight per supported design/view.
        clipped = np.clip(error, -3, 3)
        loss = np.sum(weights * (clipped * error - 0.5 * clipped**2))
        gradient = x.T @ (weights * clipped * change * gate * (1 - gate))
        gradient[1:] += 0.002 * coef[1:]
        return loss + 0.001 * sum(coef[1:] ** 2), gradient

    res = minimize(
        objective,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-12, 12)] * x.shape[1],
    )
    if not res.success:
        raise ValueError(f"Calibration failed: {res.message}")
    return {
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coef": res.x.tolist(),
        "loss": float(res.fun),
    }


def blend(old, new, features, model):
    coef = np.asarray(model["coef"])
    x = (np.asarray(features) - model["mean"]) / model["scale"]
    weight = expit(coef[0] + coef[1:] @ x[: len(coef) - 1])
    return round(1 / ((1 - weight) / old + weight / new), 4)


def run(a):
    torch.set_num_threads(1)
    ids = set(json.loads(a.roster.read_text())["ids"])
    views = {name: selected_rows(path, None, ids) for name, path in a.view}
    if len(ids) != 500 or any(
        r["split"] != "val" for rows in views.values() for r in rows.values()
    ):
        raise ValueError("Expected registered validation designs")
    excluded = {r["design_id"] for rows in views.values() for r in rows.values()}
    models, hashes = [], []
    training_prefix = None
    for mode in ("paired", "invariant"):
        path = a.models / f"{mode}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["protocol"]["mode"] != mode or (
            training_prefix is not None
            and training_prefix != state["protocol"]["sha256"]
        ):
            raise ValueError("Expected matched supervision and clean-teacher models")
        training_prefix = state["protocol"]["sha256"]
        model = SeamNet(True).eval()
        model.load_state_dict(state["weights"])
        models.append(model)
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    rows, meta = collect(
        (a.clean, a.sparse, a.broad), models, excluded, a.designs, training_prefix
    )
    gates = {k: fit(rows, k == "conditional") for k in ("constant", "conditional")}
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "calibration.json", {**meta, "models_sha256": hashes, "gates": gates}
    )
    for name, records in views.items():
        lines = {k: [] for k in ("paired", "always", "constant", "conditional")}
        for gid, record in records.items():
            base, proposals = candidates(json.loads(record["geometry_text"]), models)
            for policy, stream in lines.items():
                cs = [list(c) for c in base]
                for idx, old, new, features in proposals:
                    if policy != "paired":
                        cs[idx][3] = (
                            new
                            if policy == "always"
                            else blend(old, new, features, gates[policy])
                        )
                stream.append(
                    json.dumps({"id": gid, "text": json.dumps({"constraints": cs})})
                    + "\n"
                )
        for policy, stream in lines.items():
            data = "".join(stream).encode()
            path = a.out / f"{name}_{policy}.jsonl"
            if path.exists() and path.read_bytes() != data:
                raise ValueError("Previous calibrated output differs")
            if not path.exists():
                path.write_bytes(data)
        record_json(a.out / f"{name}_input.json", view_identity(records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("models", "clean", "sparse", "broad", "roster", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--view", nargs=2, action="append", required=True)
    p.add_argument("--designs", type=int, default=2048)
    run(p.parse_args())

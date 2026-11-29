"""Classify opposite intents on matched flat cuts using the placed sleeve and torso openings."""

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import minimize
from scipy.special import expit

from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from sewable.core.pattern import panel_point_3d
from sewable.gen.schema import text_to_pattern
from sewable.harvest.reinstantiate import harvest_design
from transfer_sleeve_witnesses import cap_edges


def alignment(geo):
    pat, _, issues = text_to_pattern(
        '{"constraints":[],"quantities":[]}', geometry_text=json.dumps(geo)
    )
    if pat.meta.get("rejected"):
        raise ValueError(issues)
    refs = cap_edges(geo)
    boxes = []
    for member in (0, 1):
        coords = []
        for half in ("f", "b"):
            name, idx = refs["left", half][member]
            edge = pat.panels[name].edges[idx]
            coords.extend(
                panel_point_3d(pat.panels[name], edge.point(t))
                for t in np.linspace(0, 1, 33)
            )
        pts = np.asarray(coords)
        center = (pts.min(axis=0) + pts.max(axis=0)) / 2
        center[1] = pts[:, 1].max()
        boxes.append(center)
    return boxes[0] - boxes[1]


def native_draft(row, data, factor, pose_delta=0):
    gid = row["id"]
    batch, body, sid = gid.split("__")
    folder = data / batch / body / sid
    params, bp = [
        folder / (sid + s) for s in ("_design_params.yaml", "_body_measurements.yaml")
    ]
    if [digest(params), digest(bp)] != row["inputs"]:
        raise ValueError("Different drafting inputs")

    seed = int(hashlib.sha256(row.get("seed_id", gid).encode()).hexdigest()[:8], 16)
    random.seed(seed)
    np.random.seed(seed)
    d = yaml.safe_load(params.read_text())["design"]
    for part in (d, d["left"]):
        part["sleeve"]["connect_ruffle"]["v"] = factor
    body_input = bp
    if pose_delta:
        from assets.bodies.body_params import BodyParameters

        body_input = BodyParameters(str(bp))
        body_input["arm_pose_angle"] += pose_delta
    return harvest_design(d, body_input, name=sid, pygarment="pygarment", fill_uncovered=False)


def program_twins(row, data, factor=1.2, require_exact=True, pose_delta=0):
    plain, plain_graph = native_draft(row, data, 1.0, pose_delta)
    positive, gathered_graph = native_draft(row, data, factor, pose_delta)
    negative = plain.copy()
    for e in cap_edges(canonical(positive)).values():
        name = e[0][0]
        negative.panels[name] = positive.panels[name].copy()
        negative.panels[name].placement = copy.deepcopy(plain.panels[name].placement)
    if require_exact and canonical(positive, False) != canonical(negative, False):
        raise ValueError("Flat observations no longer identical")
    return plain, plain_graph, positive, gathered_graph, negative


def observe(row, data):
    _, _, positive, _, negative = program_twins(row, data)
    return {
        k: alignment(canonical(p)).tolist()
        for k, p in (("gather", positive), ("error", negative))
    }


def collect(folder, data, out):
    members = {}
    for p in sorted(folder.glob("rand*.json")):
        row = json.loads(p.read_text())
        if not any(
            r["condition"] == "bilateral"
            and r["mask"] == "all_caps"
            and r["same_flat_input"]
            for r in row["cases"]
        ):
            continue
        path = out / p.name
        if not path.exists():
            record_json(path, {"id": row["id"], "observations": observe(row, data)})
        result = json.loads(path.read_text())
        if result["id"] != row["id"]:
            raise ValueError("Changed design")
        members[result["id"]] = result["observations"]
    expected = json.loads((folder / "summary.json").read_text())["groups"][
        "bilateral/all_caps"
    ]["same_flat_input"]
    if len(members) != expected:
        raise ValueError("Incomplete exact collisions")
    return members


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "training": digest(a.training / "summary.json"),
            "confirmation": digest(a.confirmation / "summary.json"),
            "endpoint": "both classes correct per exact bilateral flat-input pair; three placed bounding-box offsets, unit L2 logistic classifier",
            "translation_noise_mm": [0, 2, 5, 10],
            "noise_repeats": 128,
        },
    )
    train = collect(a.training, a.dataset, a.out)

    def stack(rows):
        return np.asarray([[r["gather"], r["error"]] for r in rows.values()])

    data = stack(train).reshape(-1, 3)
    targets = np.tile([1, 0], len(train))
    center = data.mean(axis=0)
    scale = data.std(axis=0)
    scale[scale == 0] = 1
    z = (data - center) / scale

    def loss(theta):
        w, bias = theta[:3], theta[3]
        logits = z @ w + bias
        residual = expit(logits) - targets
        value = np.logaddexp(0, logits).sum() - targets @ logits + w @ w / 2
        return value, np.r_[z.T @ residual + w, residual.sum()]

    fit = minimize(loss, np.zeros(4), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    weights, bias = fit.x[:3], fit.x[3]

    def predict(points):
        return (((points - center) / scale @ weights + bias) > 0).astype(int)

    record_json(
        a.out / "model.json",
        {
            "ids": sorted(train),
            "center": center.tolist(),
            "scale": scale.tolist(),
            "weights": weights.tolist(),
            "bias": float(bias),
        },
    )
    test = collect(a.confirmation, a.dataset, a.out)
    if set(test) & set(train):
        raise ValueError("Training overlap")
    x = stack(test)
    y = predict(x)
    summary = {
        "designs": len(test),
        "positive_correct": int(y[:, 0].sum()),
        "negative_correct": int((1 - y[:, 1]).sum()),
        "both": int((y[:, 0] > y[:, 1]).sum()),
        "rows": dict(zip(test, y.tolist())),
    }
    rng = np.random.default_rng(323)
    noise = rng.normal(size=(128, len(x), 1, 3))
    for sd in (0, 2, 5, 10):
        obs = x[None, :, :, :] + sd * noise
        pred = predict(obs)
        summary[f"mean_both_fraction_{sd}mm"] = float(
            (pred[:, :, 0] > pred[:, :, 1]).mean()
        )
    record_json(a.out / "test.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("training", "confirmation", "dataset", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())

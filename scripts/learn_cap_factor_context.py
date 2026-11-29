"""Learn a bounded correction to a sleeve factor from the observed cap and neighboring outlines."""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch import nn

from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from fit_bilateral_sleeve_factors import factor_densities
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from transfer_sleeve_witnesses import cap_edges


def shape(panel, idx, scale):
    v = np.asarray(panel["verts"], dtype=float)
    ends = panel.get("ep", [(i, (i + 1) % len(v)) for i in range(len(v))])
    a, b = ends[idx]
    u = v[b] - v[a]
    mid = (v[a] + v[b]) / 2
    adjacent = sorted(
        np.linalg.norm(v[n] - v[m])
        for j, (m, n) in enumerate(ends)
        if j != idx and (m in (a, b) or n in (a, b))
    )
    geometry = [
        *abs(u),
        *np.ptp(v, axis=0),
        *abs(v.mean(axis=0) - mid),
        min(adjacent, default=0),
        max(adjacent, default=0),
    ]
    token = panel["edges"][idx]
    controls = np.zeros(4)
    if token[0] in ("cubic", "quad"):
        a = np.asarray(token[1:], dtype=float).ravel()
        controls[: len(a)] = abs(a)
    elif token[0] == "arc":
        controls[0] = abs(float(token[1]))
    return [*(np.asarray(geometry) / scale), *(controls / scale), len(v) / 10]


def features(g, fit):
    es = list(cap_edges(g).values())
    if len(es) != 4:
        raise ValueError("Expected four cap segments")
    sizes = oriented_lengths(g)
    ls = np.array([sizes[e] for e in es])
    obs = ls[:, 0] / ls[:, 1]
    panels = {p["name"]: p for p in g["panels"]}
    descriptors = [
        shape(panels[n], i, ls[k, 1]) for k, e in enumerate(es) for n, i in e
    ]
    rows = []
    for side in (0, 1):
        i = 2 * side
        grid, _, _, density = factor_densities(obs, i, fit)
        cdf = np.cumsum(density)
        q = grid[np.searchsorted(cdf, np.array([0.05, 0.5, 0.95]) * cdf[-1])]
        order = [i, i + 1, i ^ 2, (i ^ 2) + 1]
        numeric = [
            *np.log(obs[order]),
            *np.log(ls[order, 1]),
            q[1],
            q[1] - q[0],
            q[2] - q[1],
        ]
        full = [
            *numeric,
            *(
                f
                for j in order
                for feat in descriptors[2 * j : 2 * j + 2]
                for f in feat
            ),
        ]
        rows.append((numeric, full, q))
    return rows


def network(dim):
    model = nn.Sequential(
        nn.Linear(dim, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1)
    )
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def decision(model, x, q):
    shift = torch.tanh(model(x).squeeze(-1))
    return q[:, 1] + shift * torch.where(
        shift >= 0, q[:, 2] - q[:, 1], q[:, 1] - q[:, 0]
    )


def train(a):
    fit = json.loads(a.fit.read_text())
    allowed = set(fit["designs"])
    seen = set()
    data = []
    hashes = [hashlib.sha256() for _ in range(3)]
    with a.clean.open("rb") as c, a.sparse.open("rb") as s, a.broad.open("rb") as b:
        for lines in islice(zip(c, s, b, strict=True), fit["limit"]):
            for h, line in zip(hashes, lines):
                h.update(line)
            rows = [json.loads(x) for x in lines]
            base = rows[0]
            design = base["design_id"]
            if (
                design in seen
                or design not in allowed
                or "__default_body__" not in base["id"]
            ):
                continue
            if any(
                r["id"] != base["id"]
                or r["split"] != "train"
                or r["messages"][-1] != base["messages"][-1]
                for r in rows
            ):
                raise ValueError("Different training twins")
            clean = json.loads(base["geometry_text"])
            edges = list(cap_edges(clean).values())
            truth = relations(base["messages"][-1]["content"][0]["text"])
            if len(edges) != 4 or not all(
                len(truth[pair(*e)]) == 1
                and truth[pair(*e)][0][:3] == ["gather", list(e[0]), list(e[1])]
                for e in edges
            ):
                continue
            ref = [truth[pair(*e)][0][3] for e in edges]
            if ref[0] != ref[1] or ref[2] != ref[3]:
                continue
            seen.add(design)
            short = [oriented_lengths(clean)[e][1] for e in edges]
            for r in rows:
                for side, (x, y, q) in enumerate(
                    features(json.loads(r["geometry_text"]), fit)
                ):
                    data.append(
                        (
                            x,
                            y,
                            q,
                            np.log(ref[side * 2]),
                            np.mean(short[2 * side : 2 * side + 2]),
                        )
                    )
    if seen != allowed or [h.hexdigest() for h in hashes] != fit["prefix_sha256"]:
        raise ValueError("Different training designs or source content")
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cols = list(zip(*data))
    q, target, w = [torch.tensor(np.array(t), dtype=torch.float32) for t in cols[2:]]
    result = {}
    for col, name in enumerate(("lengths", "outline")):
        torch.manual_seed(323)
        x = torch.tensor(np.array(cols[col]), dtype=torch.float32)
        mean = x.mean(0)
        sd = x.std(0).clamp_min(0.01)
        x = ((x - mean) / sd).clamp(-8, 8)
        model = network(x.shape[1])
        opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.003)
        for epoch in range(60):
            for idx in torch.randperm(len(x)).split(128):
                y = decision(model, x[idx], q[idx])
                delta = w[idx] * (torch.exp(target[idx] - y) - 1)
                loss = torch.nn.functional.smooth_l1_loss(
                    delta, torch.zeros_like(delta), beta=1.0
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        result[name] = {
            "weights": {k: v.detach().tolist() for k, v in model.state_dict().items()},
            "mean": mean.tolist(),
            "sd": sd.tolist(),
        }
    record_json(
        a.out / "model.json",
        {
            "source": digest(Path(__file__)),
            "fit": digest(a.fit),
            "samples": len(data),
            "designs": len(seen),
            "heads": result,
        },
    )


def load_heads(doc):
    result = {}
    for k, v in doc["heads"].items():
        m = network(len(v["mean"]))
        m.load_state_dict({n: torch.tensor(w) for n, w in v["weights"].items()})
        m.eval()
        result[k] = (m, torch.tensor(v["mean"]), torch.tensor(v["sd"]))
    return result


def predict_factors(g, fit, heads):
    feats = features(g, fit)
    q = torch.tensor(np.array([r[2] for r in feats]), dtype=torch.float32)
    result = {"mixture": [round(float(x), 4) for x in np.exp([r[2][1] for r in feats])]}
    with torch.no_grad():
        for j, name in enumerate(("lengths", "outline")):
            x = torch.tensor([r[j] for r in feats], dtype=torch.float32)
            model, mean, sd = heads[name]
            y = decision(model, ((x - mean) / sd).clamp(-8, 8), q).exp()
            result[name] = [round(float(v), 4) for v in y]
    return result, [np.exp(r[2][[0, 2]]).tolist() for r in feats]


def score(a):
    fit = json.loads(a.fit.read_text())
    doc = json.loads(a.model.read_text())
    if doc["source"] != digest(Path(__file__)) or doc["fit"] != digest(a.fit):
        raise ValueError("Different trained context model")
    heads = load_heads(doc)
    torch.set_num_threads(1)
    det = json.loads((a.detection / "results.json").read_text())
    ids = {r["id"] for r in det["rows"] if r["cohort"] == "test"}
    design = {r["design"] for r in det["rows"] if r["cohort"] == "test"}
    if design & set(fit["designs"]):
        raise ValueError("Training overlap")
    clean = selected_rows(a.clean, None, ids)
    traces = []
    summary = {}
    for view, path in (("clean", a.clean), ("sparse", a.sparse), ("broad", a.broad)):
        raw = clean if view == "clean" else selected_rows(path, None, ids)
        for r in det["rows"]:
            if r["cohort"] != "test" or r["view"] != view:
                continue
            rid = r["id"]
            c = clean[rid]
            g = json.loads(raw[rid]["geometry_text"])
            values, intervals = predict_factors(g, fit, heads)
            sizes = oriented_lengths(json.loads(c["geometry_text"]))
            truth = relations(c["messages"][-1]["content"][0]["text"])
            for i, e in enumerate(cap_edges(g).values()):
                ref = truth[pair(*e)][0][3]
                short = sizes[e][1]
                bounds = intervals[i // 2]
                traces.append(
                    {
                        "id": rid,
                        "view": view,
                        "index": i,
                        "available": bool(r["scores"]),
                        "asymmetry": r["asymmetry"],
                        "broken": r["broken"][i],
                        "factor": ref,
                        "short": short,
                        "estimate": {n: v[i // 2] for n, v in values.items()},
                        "interval_can_pass": abs(
                            short * ref / np.clip(ref, *bounds) - short
                        )
                        <= 3.0,
                    }
                )
        for scope in ("all", "available"):
            sub = [
                r
                for r in traces
                if r["view"] == view and (scope == "all" or r["available"])
            ]
            summary[view + "_" + scope] = {
                "n": len(sub),
                "broken": sum(r["broken"] for r in sub),
                "interval_can_pass": sum(r["interval_can_pass"] for r in sub),
                "passes": {
                    n: [
                        sum(
                            abs(
                                r["short"] * r["factor"] / r["estimate"][n] - r["short"]
                            )
                            <= 3
                            for r in sub
                            if b is None or r["broken"] == b
                        )
                        for b in (None, True)
                    ]
                    for n in heads.keys() | {"mixture"}
                },
            }
    # Convert NumPy comparison scalars before strict JSON serialization.
    payload = json.loads(
        json.dumps(
            {"model": digest(a.model), "summary": summary, "rows": traces},
            default=lambda v: v.item(),
        )
    )
    record_json(a.out, payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for name in ("train", "score"):
        q = sub.add_parser(name)
        keys = ("fit", "clean", "sparse", "broad", "out") + (
            ("detection", "model") if name == "score" else ()
        )
        for k in keys:
            q.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    (train if a.mode == "train" else score)(a)

"""Predict declared gather amounts with both seam edges and all their vertices hidden."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import oriented_lengths, view_identity
from panel_shape_prior import topology
from prepare_recovered_drapes import record_json
from sewable.core.constraints import GATHER_MIN


def masked_shape(panels, target):
    excluded = defaultdict(set)
    for name, edge in target:
        panel = panels[name]
        n = len(panel["verts"])
        ends = panel["ep"][edge] if "ep" in panel else (edge, (edge + 1) % n)
        excluded[name].update(ends)
    key = tuple((topology(panels[name]), i) for name, i in target)
    features = []
    for name, hidden in excluded.items():
        vertices = [v for j, v in enumerate(panels[name]["verts"]) if j not in hidden]
        if len(vertices) > 1:
            xy = np.asarray(vertices)
            features.extend((xy[1:] - xy[0]).ravel())
    return key, np.asarray(features, dtype=float)


def factors(model, x):
    center, scale, mean, coef, bounds, prior = model
    log_ratio = mean + ((x - center) / scale) @ coef
    value = np.exp(np.clip(log_ratio, *bounds))
    return {"shape": round(float(value), 4), "prior": prior}


def fit(path, excluded, limit):
    groups = defaultdict(list)
    seen = set()
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for line in islice(f, limit):
            digest.update(line)
            r = json.loads(line)
            design = r["design_id"]
            if (
                r["split"] != "train"
                or r["meta"].get("perturb_geometry")
                or design in excluded
            ):
                raise ValueError("Training split or geometry mismatch")
            if "__default_body__" not in r["id"] or design in seen:
                continue
            seen.add(design)
            cal = hashlib.sha256(design.encode()).digest()[0] < 64
            obj = json.loads(r["geometry_text"])
            lengths = oriented_lengths(obj)
            panels = {p["name"]: p for p in obj["panels"]}
            for cs in relations(r["messages"][-1]["content"][0]["text"]).values():
                if len(cs) != 1 or cs[0][0] != "gather":
                    continue
                c = cs[0]
                edge = tuple(map(tuple, c[1:3]))
                if edge not in lengths or min(lengths[edge]) <= 0:
                    continue
                key, x = masked_shape(panels, edge)
                groups[key].append((cal, x, c[3], lengths[edge]))
    bank = {}
    for key, group in groups.items():
        train = [v for v in group if not v[0]]
        valid = [v for v in group if v[0]]
        if len(train) < 20 or len(valid) < 10:
            continue
        x = np.vstack([v[1] for v in train])
        y = np.log([v[2] for v in train])
        center, scale = x.mean(axis=0), x.std(axis=0).clip(min=1.0)
        z = (x - center) / scale
        coef = np.linalg.solve(z.T @ z + 10 * np.eye(z.shape[1]), z.T @ (y - y.mean()))
        model = (
            center,
            scale,
            y.mean(),
            coef,
            (y.min(), y.max()),
            round(float(np.median(np.exp(y))), 4),
        )
        errors = [abs(v[3][0] / factors(model, v[1])["shape"] - v[3][1]) for v in valid]
        bank[key] = model, bool(np.quantile(errors, 0.9, method="higher") <= 3)
    return bank, {
        "training_sha256": digest.hexdigest(),
        "designs": len(seen),
        "roles": len(bank),
        "admitted_roles": sum(g for _, g in bank.values()),
    }


def run(a):
    archive = json.loads((a.archive / "protocol.json").read_text())
    roster = set(json.loads(a.roster.read_text())["ids"])
    clean, data, pred = (
        selected_rows(p, None, roster) for p in (a.clean, a.damaged, a.predictions)
    )
    identity = hashlib.sha256(
        json.dumps([(k, v["text"]) for k, v in sorted(pred.items())]).encode()
    ).hexdigest()
    if (
        identity != archive["predictions"]
        or view_identity(data) != archive["damage"]
        or view_identity(clean) != archive["clean"]
    ):
        raise ValueError("Incompatible frozen inputs")
    bank, info = fit(a.train, {r["design_id"] for r in clean.values()}, a.train_limit)
    a.out.mkdir(parents=True, exist_ok=True)
    info.update(
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        predictions=identity,
        clean=archive["clean"],
        damage=archive["damage"],
        train_limit=a.train_limit,
    )
    record_json(a.out / "fit.json", info)
    failures = json.loads(a.audit.read_text())
    if failures["n"] != len(archive["ids"]):
        raise ValueError("Mismatch in archived audit roster")
    tags = {
        (e["id"], tuple(map(tuple, e["pair"]))): e["event"] for e in failures["events"]
    }
    counts = Counter()
    for rid in archive["ids"][: a.limit]:
        obj = json.loads(data[rid]["geometry_text"])
        panels = {p["name"]: p for p in obj["panels"]}
        clean_lengths = oriented_lengths(json.loads(clean[rid]["geometry_text"]))
        truth = relations(clean[rid]["messages"][-1]["content"][0]["text"])
        updates = {}
        for pair, cs in relations(pred[rid]["text"]).items():
            if len(cs) != 1 or cs[0][0] != "gather":
                continue
            c = cs[0]
            edge = tuple(map(tuple, c[1:3]))
            key, x = masked_shape(panels, edge)
            if key not in bank:
                continue
            model, admitted = bank[key]
            values = factors(model, x)
            values["gated"] = values["shape"] if admitted else c[3]
            if any(v < 1 + GATHER_MIN for v in values.values()):
                raise ValueError("Invalid gather estimate")
            updates[edge] = values
            if len(truth.get(pair, [])) != 1 or truth[pair][0][:3] != c[:3]:
                continue
            la, lb = clean_lengths[edge]
            for group in ["all_supported", tags.get((rid, pair), "unaffected")]:
                for arm, value in {"original": c[3], **values}.items():
                    counts[group, arm, "eligible"] += 1
                    counts[group, arm, "fit"] += int(abs(la / value - lb) <= 3)
        record_json(
            a.out / (hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json"),
            {
                "id": rid,
                "updates": [[list(k[0]), list(k[1]), v] for k, v in updates.items()],
            },
        )
    record_json(
        a.out / ("counts_" + str(len(archive["ids"][: a.limit])) + ".json"),
        {"|".join(k): v for k, v in sorted(counts.items())},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "train",
        "archive",
        "audit",
        "roster",
        "clean",
        "damaged",
        "predictions",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--train-limit", type=int, default=16000)
    run(p.parse_args())

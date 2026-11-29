"""Test whether estimated widespread vertex motion can identify unreliable gather donors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import view_identity
from learn_paired_panel_repairs import bounded_step, features, load
from prepare_recovered_drapes import record_json


def moving_fraction(geometry, models):
    counts = {p["name"]: len(p["verts"]) for p in geometry["panels"]}
    moving = covered = 0
    for name, key, _, x, n in features(geometry, {}):
        if key in models:
            motions = bounded_step(x[:n], models[key]["geometry"])[: counts[name]]
            moving += int((np.linalg.norm(motions, axis=1) > 1).sum())
            covered += len(motions)
    return moving / covered if covered else None


def fit(sparse, broad, exclude, models, limit, minimum):
    rows = []
    seen = set()
    with sparse.open("rb") as f, broad.open("rb") as h:
        for l, r in zip(f, h, strict=True):
            a = json.loads(l)
            b = json.loads(r)
            d = a["design_id"]
            if (
                a["id"] != b["id"]
                or d != b["design_id"]
                or a["split"] != "train"
                or b["split"] != "train"
            ):
                raise ValueError("Unmatched training views")
            if d in exclude or d in seen or "__default_body__" not in a["id"]:
                continue
            if a["messages"][-1] != b["messages"][-1]:
                raise ValueError("Unmatched reference program")
            seen.add(d)
            rows.append(
                {
                    "design": d,
                    "sparse": moving_fraction(json.loads(a["geometry_text"]), models),
                    "broad": moving_fraction(json.loads(b["geometry_text"]), models),
                    "digest": hashlib.sha256(l + r).hexdigest(),
                }
            )
            if len(rows) == limit:
                break
    if len(rows) != limit:
        raise ValueError("Insufficient disjoint training designs")
    # A fixed grid and the lower threshold on ties favor abstention from transfer.
    fit_rows = [
        r for r in rows[:minimum] if r["sparse"] is not None and r["broad"] is not None
    ]
    if not fit_rows:
        raise ValueError("No supported training twins")

    def correct(t):
        return sum((r["sparse"] <= t) + (r["broad"] > t) for r in fit_rows)

    threshold = max((i / 100 for i in range(101)), key=correct)
    return threshold, rows


def run(a):
    models, meta = load(a.weights)
    views = []
    protected = set(meta["designs"])
    full = set(json.loads(a.roster.read_text())["ids"])
    for name, data, base, transfer in a.view:
        rows = selected_rows(data, None, full)
        g, t = (
            json.loads((Path(p) / "protocol.json").read_text())
            for p in (base, transfer)
        )
        if (
            any(
                g[k] != t[k]
                for k in ("ids", "clean", "damage", "predictions", "weights")
            )
            or g["damage"] != view_identity(rows)
            or g["weights"] != hashlib.sha256(a.weights.read_bytes()).hexdigest()
        ):
            raise ValueError("Unmatched view or underlying correction")
        if t["treated_arm"] != "quieter_peer":
            raise ValueError("Expected the displacement-selected opposite-side donor")
        protected.update(r["design_id"] for r in rows.values())
        views.append((name, rows, g, Path(base), Path(transfer)))
    threshold, training = fit(
        a.train_sparse, a.train_broad, protected, models, a.train_limit, a.fit_count
    )
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "calibration.json",
        {
            "rows": training,
            "fit_count": a.fit_count,
            "threshold": threshold,
            "feature": "fraction of covered vertices whose geometry-only displacement exceeds 1 mm",
        },
    )
    for name, rows, protocol, base, transfer in views:
        dest = a.out / name
        dest.mkdir(exist_ok=True)
        record_json(
            dest / "protocol.json",
            {
                **protocol,
                "routing_training": hashlib.sha256(
                    json.dumps(training).encode()
                ).hexdigest(),
                "threshold": threshold,
                "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        )
        for rid in protocol["ids"][: a.limit]:
            f = hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json"
            old, new = (json.loads((p / f).read_text()) for p in (base, transfer))
            if (
                old["id"] != rid
                or new["id"] != rid
                or old["active"] != new["active"]
                or old["broken"] != new["broken"]
            ):
                raise ValueError("Incompatible archived arms")
            risk = moving_fraction(json.loads(rows[rid]["geometry_text"]), models)
            use = risk is not None and risk <= threshold
            ordinary = old["arms"]["otherwise_old"]
            donor = new["arms"]["otherwise_old"]
            record_json(
                dest / f,
                {
                    "id": rid,
                    "broken": old["broken"],
                    "risk": risk,
                    "use_donor": use,
                    "arms": {
                        "conditional": donor if use else ordinary,
                        "no_donor": ordinary,
                        "donor": donor,
                    },
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("train-sparse", "train-broad", "weights", "roster", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--view",
        nargs=4,
        action="append",
        required=True,
        metavar=("NAME", "RECORDS", "BASE", "TRANSFER"),
    )
    p.add_argument("--train-limit", type=int, default=384)
    p.add_argument("--fit-count", type=int, default=256)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if not 0 < a.fit_count < a.train_limit:
        p.error("Fit and check sets must both be nonempty")
    run(a)

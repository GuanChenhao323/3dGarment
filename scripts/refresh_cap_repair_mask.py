"""Update the damage decision when an outline prediction changes the repair target."""

import argparse
import json
from pathlib import Path

import torch
from calibrate_sleeve_repair_harm import select_policy, statistics
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import oriented_lengths
from learn_cap_factor_context import load_heads, predict_factors
from learn_paired_panel_repairs import load
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from repair_localized_sleeves import evaluate_case
from route_cap_factor_context import gate_scores
from transfer_sleeve_witnesses import cap_edges, held_out_models

CUTS = (3, 4.5, 6, 9)


def read(p):
    return json.loads(p.read_text())


def masks(scores, thresholds, sizes, factors, active):
    original = [p > thresholds["mixture"] for p in scores.get("mixture", [])]
    residual = [abs(a / f - b) for (a, b), f in zip(sizes, factors, strict=True)]
    out = {}
    for cut in CUTS:
        fresh = [r > cut for r in residual] if active and original else original
        out[f"recompute_{cut}"] = fresh
        out[f"expand_{cut}"] = [p or q for p, q in zip(original, fresh, strict=True)]
    return out


def run(a):
    torch.set_num_threads(1)
    fit = read(a.fit)
    det = read(a.detection / "results.json")
    model = read(a.model)
    cal = read(a.gates / "calibration.json")
    risk = read(a.risk / "protocol.json")
    if (
        model["fit"] != digest(a.fit)
        or cal["model"] != digest(a.model)
        or cal["detector"] != digest(a.detection / "results.json")
        or cal["predictor"] != digest(a.archive / "paired.pt")
        or risk["weights"] != digest(a.weights)
    ):
        raise ValueError("Different source models")
    heads = load_heads(model)
    weights, _ = load(a.weights)
    grid = {
        f"{method}_{cut}/routed": (method, cut)
        for method in ("recompute", "expand")
        for cut in CUTS
    }
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "gate": digest(a.gates / "calibration.json"),
            "solver": digest(Path(__file__).with_name("repair_localized_sleeves.py")),
            "risk": digest(a.risk / "protocol.json"),
            "original_repair": digest(a.original / "protocol.json"),
            "limit": a.limit,
            "cuts_mm": list(CUTS),
            "primary": "refresh by residual above 3 mm when noncap gate opens; compare both mask and factor interventions",
            "calibration": "exact simultaneous 95% bounds across eight corrected-factor alternatives; fallback untreated",
        },
    )
    seen = set()
    for cohort in ("calibration", "test"):
        group = [r for r in det["rows"] if r["cohort"] == cohort]
        ids = set(sorted({r["id"] for r in group})[: a.limit])
        designs = {r["design"] for r in group if r["id"] in ids}
        if len(designs) != len(ids) or designs & (seen | set(fit["designs"])):
            raise ValueError("Overlapping designs")
        seen.update(designs)
        net = held_out_models(a.archive, a.training_clean, designs)["paired"]
        clean = selected_rows(a.clean, None, ids)
        cases = {}
        for view, path in (
            ("clean", a.clean),
            ("sparse", a.sparse),
            ("broad", a.broad),
        ):
            data = clean if view == "clean" else selected_rows(path, None, ids)
            for row in group:
                rid = row["id"]
                if rid not in ids or row["view"] != view:
                    continue
                name = rid.split("__")[-1].split(":")[0] + "_" + view + ".json"
                file = a.out / (cohort + "_" + name)
                if not file.exists():
                    geo = json.loads(data[rid]["geometry_text"])
                    factors, _ = predict_factors(geo, fit, heads)
                    gate = gate_scores(geo, fit, net)
                    active = gate["other_seams"] > cal["cutoffs"]["other_seams"]
                    side = factors["outline"] if active else factors["mixture"]
                    full = [side[0], side[0], side[1], side[1]]
                    lengths = oriented_lengths(geo)
                    sizes = [lengths[k] for k in cap_edges(geo).values()]
                    flags = masks(row["scores"], det["thresholds"], sizes, full, active)
                    enriched = {
                        **row,
                        "scores": {**row["scores"], **flags} if row["scores"] else {},
                    }
                    overrides = {n + "/routed": (n, full) for n in (*flags, "mixture")}
                    rec = evaluate_case(
                        data[rid],
                        clean[rid],
                        enriched,
                        det["thresholds"],
                        net,
                        weights,
                        fit,
                        extra_cuts={n: (n, 0.5) for n in flags},
                        factor_overrides=overrides,
                    )
                    old = read(a.risk / (cohort + "_" + name))["arms"]["mixture"]
                    if rec["arms"]["mixture"] != old:
                        raise ValueError("Baseline changed")
                    if (
                        cohort == "test"
                        and rec["arms"]["mixture/routed"]
                        != read(a.original / name)["arms"]["mixture/other_seams_gate"]
                    ):
                        raise ValueError("Factor-only replay changed")
                    record_json(file, rec)
                cases.setdefault(rid, {})[view] = read(file)
        arms = next(iter(cases.values()))["clean"]["arms"]
        stats = {n: statistics(cases, n) for n in arms}
        if cohort == "calibration":
            record_json(
                a.out / "calibration.json",
                {**select_policy(stats, grid), "outcomes": stats},
            )
        else:
            record_json(
                a.out / "test.json",
                {
                    "calibration": digest(a.out / "calibration.json"),
                    "outcomes": stats,
                    "selected": read(a.out / "calibration.json")["selected"],
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "fit",
        "detection",
        "model",
        "gates",
        "risk",
        "weights",
        "original",
        "archive",
        "training-clean",
        "clean",
        "sparse",
        "broad",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--limit", type=int)
    run(p.parse_args())

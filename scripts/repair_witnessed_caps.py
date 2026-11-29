"""Trace sleeve factor decisions into bounded repairs on the identical independent garments."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import oriented_lengths, view_identity
from learn_paired_panel_repairs import implicated_edges, load, proposed
from learn_panel_seam_context import predict
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from repair_single_endpoint import choices, guarded_proposal
from score_repair_geometry import samples
from transfer_sleeve_witnesses import cap_edges, held_out_models, policies


def run(a):
    study = json.loads(a.selection.read_text())
    ids = set(json.loads(a.roster.read_text())["ids"])
    if (
        hashlib.sha256(a.roster.read_bytes()).hexdigest() != study["roster"]
        or hashlib.sha256(a.weights.read_bytes()).hexdigest() != study["weights"]
    ):
        raise ValueError("Unmatched registration")
    arms = (
        "original",
        "donor",
        "median_other_three",
        "same_sleeve",
        "same_sleeve_four",
        "witnessed",
        "target_witnessed",
        "quiet_target_witnessed",
    )
    if a.median_check:
        arms = ("original", "median_other_three", "same_sleeve", "same_sleeve_four")
    fit = json.loads(a.factor_model.read_text()) if a.factor_model else None
    if fit:
        if (
            hashlib.sha256(a.factor_model.read_bytes()).hexdigest()
            != study["factor_model"]
        ):
            raise ValueError("Different bilateral fit")
        arms = (
            "original",
            "median_other_three",
            "median_all_four",
            "shared_model",
            "separate_model",
            "mixture_model",
        )
    models, _ = load(a.weights)
    clean = selected_rows(a.clean, None, ids)
    nets = held_out_models(
        a.archive, a.training_clean, {r["design_id"] for r in clean.values()}
    )
    if a.only_model:
        nets = {a.only_model: nets[a.only_model]}
    native_ids = (
        set(json.loads(a.native_roster.read_text())["ids"])
        if a.native_roster
        else set()
    )
    if native_ids and (not a.scope or not a.dataset or not native_ids <= ids):
        raise ValueError("Native export requires the matching scoped study and dataset")
    scopes = (
        ("full", "target", "others", "target_without_gate") if a.scope else ("full",)
    )
    if a.scope:
        if not fit:
            raise ValueError("Scoped study requires the frozen bilateral fit")
        arms = ("original", "median_all_four", "mixture_model")
    if a.omit_target:
        from fit_bilateral_sleeve_factors import OMITTED_ARMS

        if not fit:
            raise ValueError("Omission requires the trained bilateral model")
        arms = ("original", "median_other_three", "mixture_model", *OMITTED_ARMS)

    def arm_name(scope, arm):
        return scope + "_" + arm if a.scope else arm

    if any(
        hashlib.sha256((a.archive / (name + ".pt")).read_bytes()).hexdigest()
        != study["predictors"][name]
        for name in nets
    ):
        raise ValueError("Unmatched predictor")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "input": hashlib.sha256(a.selection.read_bytes()).hexdigest(),
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "arms": [arm_name(scope, arm) for arm in arms for scope in scopes],
            "models": list(nets),
            **(
                {"native_ids": sorted(native_ids), "scopes": list(scopes)}
                if a.scope
                else {}
            ),
        },
    )
    for view, source in [("clean", a.clean), ("sparse", a.sparse), ("broad", a.broad)]:
        data = clean if view == "clean" else selected_rows(source, None, ids)
        if view_identity(data) != study["inputs"][view]:
            raise ValueError("Different input geometry")
        for model, net in nets.items():
            selected = sorted(
                [
                    r
                    for r in study["traces"]
                    if (r["view"], r["model"]) == (view, model)
                ],
                key=lambda r: r["id"],
            )
            for trace in selected[: a.limit]:
                rid = trace["id"]
                out = a.out / (
                    view
                    + "_"
                    + model
                    + "_"
                    + hashlib.sha256(rid.encode()).hexdigest()[:16]
                    + ".json"
                )
                if out.exists():
                    continue
                edge = tuple(map(tuple, trace["edge"]))
                k = pair(*edge)
                cleantext = clean[rid]["geometry_text"]
                cad = data[rid]["geometry_text"]
                geo = json.loads(cad)
                truth = clean[rid]["messages"][-1]["content"][0]["text"]
                pristine, oracle = decode(truth, cleantext)
                rawref, _ = decode(truth, cad)
                pv, _ = valid_seams(pristine, oracle)
                dv, _ = valid_seams(rawref, oracle)
                cs = predict(net, geo)
                text = json.dumps({"constraints": cs, "quantities": []})
                labels = relations(text)
                group = cap_edges(geo)
                role = next(role for role, e in group.items() if e == edge)
                options, _ = policies(group, role, geo, labels, models)
                if fit:
                    from fit_bilateral_sleeve_factors import posterior_factors
                    from sewable.core.constraints import GATHER_MIN

                    base = options["original"]
                    if a.omit_target:
                        options.update({arm: base for arm in OMITTED_ARMS})
                    for arm in (
                        "median_all_four",
                        "shared_model",
                        "separate_model",
                        "mixture_model",
                    ):
                        options[arm] = base
                    sizes = oriented_lengths(geo)
                    if all(
                        len(labels.get(pair(*e), [])) == 1
                        and labels[pair(*e)][0][:3]
                        == ["gather", list(e[0]), list(e[1])]
                        and min(sizes[e]) > 0
                        for e in group.values()
                    ):
                        obs = [sizes[e][0] / sizes[e][1] for e in group.values()]
                        factors, _ = posterior_factors(
                            obs, list(group).index(role), fit
                        )
                        factors["median_all_four"] = round(median(obs), 4)
                        if a.omit_target:
                            from fit_bilateral_sleeve_factors import omitted_factors

                            omitted, _ = omitted_factors(
                                obs, list(group).index(role), fit
                            )
                            factors.update(omitted)
                        for name, ratio in factors.items():
                            if ratio >= 1 + GATHER_MIN:
                                options[name] = [*base[:3], ratio]
                    truthrow = relations(truth)[k][0]
                    short = oriented_lengths(json.loads(cleantext))[edge][1]
                    for name in arms:
                        guess = options[name]
                        score = bool(
                            guess
                            and guess[:3] == truthrow[:3]
                            and abs(short * truthrow[3] / guess[3] - short) <= 3
                        )
                        if score != trace["scores"][name]:
                            raise ValueError(
                                "Different predicted factor from registered inference"
                            )
                result = {
                    "id": rid,
                    "view": view,
                    "model": model,
                    "pristine_pass": k in pv,
                    "broken": k in pv and k not in dv,
                    "arms": {},
                }
                try:
                    raw, _ = decode(text, cad)
                except ValueError as exc:
                    result["parse_failure"] = str(exc)
                    record_json(out, result)
                    continue
                initial = samples(raw)
                if a.scope:
                    target_vertices = {
                        (name, v)
                        for name, idx in k
                        for v in raw.panels[name].endpoints[idx]
                    }
                    adjacent = {
                        seam
                        for seam in dv
                        if any(
                            (name, v) in target_vertices
                            for name, idx in seam
                            for v in raw.panels[name].endpoints[idx]
                        )
                    }
                    on_target_panel = np.array(
                        [
                            name in (edge[0][0], edge[1][0])
                            for name in sorted(raw.panels)
                            for _ in raw.panels[name].edges
                            for _ in range(4)
                        ]
                    )
                if not np.array_equal(initial, samples(rawref)):
                    raise ValueError(
                        "Learned and reference decoders reconstructed different outlines"
                    )
                cleanxy = samples(pristine)
                steady = np.linalg.norm(cleanxy - initial, axis=1) <= 1e-6
                old, _ = proposed(
                    raw, geo, {}, models, "geometry", implicated_edges(geo, labels)
                )
                active = np.linalg.norm(samples(old) - initial, axis=1).max() > 1
                result["active"] = bool(active)
                export = rid in native_ids and view == "broad" and model == "paired"
                if export:
                    from export_repair_spec import native_edges

                    batch, body, sid = rid.removesuffix(":geo2con").split("__")
                    name = sid + "_specification.json"
                    native = json.loads(
                        (a.dataset / batch / body / sid / name).read_text()
                    )

                    def save_pattern(arm, pattern):
                        spec, roundtrip = native_edges(native, pattern)
                        dest = a.out / "variants" / sid / arm
                        dest.mkdir(parents=True, exist_ok=True)
                        record_json(dest / name, spec)
                        return roundtrip

                    save_pattern("pristine", pristine)
                    save_pattern("raw", raw)
                cache = {}
                for arm in arms:
                    op = options[arm]
                    key = json.dumps(op)
                    if key not in cache:
                        revised = dict(labels)
                        if op:
                            revised[k] = [op]
                        candidates = (
                            choices(raw, geo, revised, models, 10, with_keys=True)
                            if active or a.scope
                            else []
                        )
                        cache[key] = {}
                        for scope in scopes:
                            q = old if scope == "full" else raw
                            if active or scope == "target_without_gate":
                                subset = (
                                    candidates
                                    if scope == "full"
                                    else [
                                        c
                                        for c in candidates
                                        if (c[0] == k) == (scope != "others")
                                    ]
                                )
                                if subset:
                                    q, _ = guarded_proposal(raw, subset, revised, True)
                                else:
                                    q = raw
                            valid, _ = valid_seams(q, oracle)
                            diff = np.linalg.norm(samples(q) - cleanxy, axis=1)
                            metrics = {
                                "target_pass": k in valid,
                                "lost": len(dv - valid),
                                "untouched_over_1mm": int((diff[steady] > 1).sum()),
                                "mean_boundary_error_mm": float(diff.mean()),
                            }
                            if a.scope:
                                losses = dv - valid
                                metrics.update(
                                    lost_keys=sorted(
                                        [[list(a), list(b)] for a, b in losses]
                                    ),
                                    lost_touching_target=len(losses & adjacent),
                                    untouched_other_panels=int(
                                        (steady & ~on_target_panel & (diff > 1)).sum()
                                    ),
                                    target_candidates=sum(
                                        c[0] == k for c in candidates
                                    ),
                                    max_move_mm=float(
                                        np.linalg.norm(
                                            samples(q) - initial, axis=1
                                        ).max()
                                    ),
                                )
                            cache[key][scope] = (metrics, q)
                    for scope, (metrics, q) in cache[key].items():
                        name_arm = arm_name(scope, arm)
                        result["arms"][name_arm] = metrics
                        if export and scope in ("full", "target"):
                            save_pattern(name_arm, q)
                if export:
                    record_json(
                        a.out / "variants" / sid / "trace.json",
                        {
                            "id": rid,
                            "edge": trace["edge"],
                            "view": view,
                            "arms": result["arms"],
                        },
                    )
                record_json(out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "clean",
        "sparse",
        "broad",
        "selection",
        "roster",
        "weights",
        "archive",
        "training-clean",
        "out",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--median-check", action="store_true")
    p.add_argument("--factor-model", type=Path)
    p.add_argument("--scope", action="store_true")
    p.add_argument("--omit-target", action="store_true")
    p.add_argument("--only-model", choices=("paired", "invariant"))
    p.add_argument("--native-roster", type=Path)
    p.add_argument("--dataset", type=Path)
    run(p.parse_args())

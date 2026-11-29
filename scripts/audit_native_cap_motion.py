"""Compare quantized and unrounded native landmark motion under the recorded CAD actions."""

import argparse
from pathlib import Path

import numpy as np
import yaml
from anchor_cap_repairs import anchored, select_span_candidate
from edit_matched_cap_intents import decode, read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import native_draft, program_twins
from probe_program_cap_ambiguity import canonical
from project_cap_neighbors import project_neighbors
from score_repair_geometry import samples
from transfer_sleeve_witnesses import cap_edges


def native_points(native, quantized):
    if set(native.panels) != set(quantized.panels):
        raise ValueError("Different panels")
    for name, src in native.panels.items():
        dst = quantized.panels[name]
        if len(src.edges) != len(dst.edges):
            raise ValueError("Different edge counts")
        for s, t in zip(src.edges, dst.edges):
            if any(np.max(np.abs(p - q)) > 0.500001
                   for p, q in ((s.start, t.start), (s.end, t.end))):
                raise ValueError("Edge endpoints disagree beyond coordinate rounding")
    return samples(native)


def trial(row, data, previous):
    gid = row["id"]
    sid = gid.split("__")[-1]
    folder = data.joinpath(*gid.split("__"))
    arm = 10 * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())["body"]["arm_length"]
    plain, _, gathered, _, damaged = program_twins(row, data)
    raw, _ = decode(damaged)
    caps = list(cap_edges(canonical(gathered)).values())
    initial = samples(raw)
    locations = [(name, edge, t) for name in sorted(raw.panels)
                 for edge in range(len(raw.panels[name].edges)) for t in (0, .25, .5, .75)]
    adjacent = set()
    for (name, cap), _ in caps:
        endpoints = raw.panels[name].endpoints
        adjacent.update((name, j) for j, ends in enumerate(endpoints)
                        if set(ends).intersection(endpoints[cap]))
    region = np.array([(name, edge) in adjacent for name, edge, _ in locations])
    totals = {}
    for history, incoming, repair, edit_ratio, keep in (
        ("gather", gathered, gathered, 1.2 * 1.1, True),
        ("plain", damaged, plain, 1.1, False),
    ):
        original = native_points(incoming, raw)
        edit, _ = native_draft(row, data, edit_ratio)
        for task, target in (("repair", repair), ("edit", edit)):
            quant, _ = decode(target)
            native_delta = native_points(target, quant) - original
            quant_delta = samples(quant) - initial
            native_still = np.linalg.norm(native_delta, axis=1) <= 1e-6
            quant_still = np.linalg.norm(quant_delta, axis=1) <= 1e-6
            cut = raw
            if task == "edit" or not keep:
                lengths = ({s: 1.1 * raw.edge(s if keep else t).length() for s, t in caps}
                           if task == "edit" else None)
                cut = select_span_candidate(raw, caps, [
                    anchored(raw, caps, True, True, target_lengths=lengths, span=s)
                    for s in ((arm, True, True), (None, False), None)
                ])
            projected = project_neighbors(raw, cut, caps)
            variants = {"original": cut, "projected": projected}
            if "inverse_anchor" in previous:
                from select_native_cap_anchor import recover_native_anchor

                inverse = recover_native_anchor(raw, caps, projected)
                variants["inverse_anchor"] = inverse
                variants["guarded_inverse"] = select_span_candidate(raw, caps, [inverse, projected])
            for method, result in variants.items():
                delta = samples(result) - initial
                moved = np.linalg.norm(delta, axis=1) > 1
                hidden = np.where(moved & quant_still & ~native_still)[0]
                totals[f"{method}/{task}/{history}"] = {
                    "native_static_violations": int(np.sum(moved & native_still)),
                    "quantized_static_violations": int(np.sum(moved & quant_still)),
                    "motion_error_mean_mm": float(np.linalg.norm(delta - native_delta, axis=1).mean()),
                    "quantization_hidden_motion_mm": [[int(i), float(np.linalg.norm(native_delta[i])),
                                                        float(np.linalg.norm(delta[i]))] for i in hidden],
                }
                if "inverse_anchor" in previous:
                    native_move = np.linalg.norm(native_delta, axis=1)
                    residual = np.linalg.norm(delta - native_delta, axis=1)
                    small = region & (native_move <= 1)
                    totals[f"{method}/{task}/{history}"]["sleeve"] = {
                        "points": int(region.sum()), "mean_error_mm": float(residual[region].mean()),
                        "max_error_mm": float(residual[region].max()), "small_moves": int(small.sum()),
                        "over_1mm_error_small_moves": int(np.sum(small & (residual > 1))),
                        "max_error_location": locations[np.flatnonzero(region)[np.argmax(residual[region])]],
                    }
                if method in ("inverse_anchor", "guarded_inverse"):
                    totals[f"{method}/{task}/{history}"]["native_violations"] = [
                        {"location": locations[i], "candidate_mm": float(np.linalg.norm(delta[i])),
                         "reference_mm": float(np.linalg.norm(native_delta[i]))}
                        for i in np.flatnonzero(moved & native_still)]
    for name in variants:
        for task in ("repair", "edit"):
            replay = sum(totals[f"{name}/{task}/{h}"]["quantized_static_violations"] for h in ("plain", "gather"))
            if replay != previous[name]["10"][task + "_unchanged_samples_moved"]:
                raise ValueError("Archived quantized preservation count did not replay")
    return totals


def run(a):
    ids = read(a.registration)["cases"]
    if read(a.previous / "protocol.json")["registration"] != digest(a.registration):
        raise ValueError("Different projection registration")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {
        "source": digest(Path(__file__)), "registration": digest(a.registration),
        "cohort": digest(a.cohort / "summary.json"), "previous": digest(a.previous / "summary.json"),
        "native_stationary_mm": 1e-6, "allowed_motion_mm": 1.0, "policy": "supplied actions",
    })
    totals = {}
    for gid in ids:
        name = gid.split("__")[-1] + ".json"
        f = a.out / name
        if not f.exists():
            row, old = read(a.cohort / name), read(a.previous / name)
            if gid != row["id"] or gid != old["id"]:
                raise ValueError("Different donor")
            record_json(f, {"id": gid, "rows": trial(row, a.dataset, old)})
        case = read(f)
        if case["id"] != gid:
            raise ValueError("Different saved donor")
        for method in sorted({k.split("/")[0] for k in case["rows"]}):
            rows = [v for k, v in case["rows"].items() if k.split("/")[0] == method]
            t = totals.setdefault(method, {})
            for key in ("quantized_static_violations", "native_static_violations"):
                count = sum(v[key] for v in rows)
                t[key] = t.get(key, 0) + count
                t.setdefault(key + "_designs", [])
                if count:
                    t[key + "_designs"].append(gid)
    record_json(a.out / "summary.json", {"designs": len(ids), "methods": totals})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "registration", "cohort", "previous", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())

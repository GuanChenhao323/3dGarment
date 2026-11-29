"""Swap one disputed seam trigger while fixing all other triggers, point motions and edit requests."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from attribute_repair_support import valid_seams
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair, substituted_target
from evaluate_contextual_seam_lengths import selected_rows
from learn_paired_panel_repairs import implicated_edges, load, proposed
from measure_secondary_gather_edit import decode
from prepare_recovered_drapes import record_json
from score_paired_panel_repairs import grade_edit
from score_repair_geometry import samples


def triggered_pairs(geo, labels):
    return {
        pair(a, b)
        for stitch in geo["stitches"]
        for a, b in [stitch[:2]]
        if implicated_edges({"stitches": [stitch]}, labels)
    }


def substitute(context, target, donor):
    updated = context - {target}
    if target in donor:
        updated.add(target)
    return updated


def candidate(triggers, raw, geo, models, oracle, ref, cache):
    key = frozenset(triggers)
    if key not in cache:
        edges = {edge for seam in key for edge in seam}
        q, info = proposed(raw, geo, {}, models, "geometry", edges)
        ok, full = valid_seams(q, oracle)
        error = float(np.linalg.norm(samples(q) - ref, axis=1).mean())
        cache[key] = (q, ok, full, error, info["degenerate"])
    return cache[key]


def run(a):
    all_ids = json.loads((a.drapes / "roster.json").read_text())["selected"]
    ids = {gid + ":geo2con" for gid in all_ids}
    damaged, clean, generator, panel = (
        selected_rows(p, None, ids)
        for p in (a.damaged, a.clean, a.generator, a.named_edges)
    )
    models, meta = load(a.weights)
    if set(meta["designs"]) & {r["design_id"] for r in clean.values()}:
        raise ValueError("Overlapping training designs")
    if (
        hashlib.sha256(a.weights.read_bytes()).hexdigest()
        != json.loads((a.drapes / "roster.json").read_text())["weights"]
    ):
        raise ValueError("Displacement weights changed")
    a.out.mkdir(parents=True, exist_ok=True)
    for rid in sorted(ids):
        sid = rid.removesuffix(":geo2con").split("__")[-1]
        d, c = damaged[rid], clean[rid]
        truth = c["messages"][-1]["content"][0]["text"]
        if d["messages"][-1] != c["messages"][-1]:
            raise ValueError("Mismatched twins")
        geo = json.loads(d["geometry_text"])
        gs, ps = generator[rid]["text"], panel[rid]["text"]
        protocol = hashlib.sha256(
            json.dumps([rid, geo, c["geometry_text"], truth, gs, ps]).encode()
        ).hexdigest()
        dest = a.out / (sid + ".json")
        if dest.exists():
            if json.loads(dest.read_text())["protocol"] != protocol:
                raise ValueError("Conflicting case")
            continue
        raw, oracle = decode(truth, d["geometry_text"])
        clean_pattern, _ = decode(truth, c["geometry_text"])
        true = relations(truth)
        g, p = triggered_pairs(geo, relations(gs)), triggered_pairs(geo, relations(ps))
        valid, _ = valid_seams(raw, oracle)
        groups = {
            pair(*k): tag
            for k, tag in json.loads((a.drapes / sid / "groups.json").read_text())
        }
        chosen = {}
        for tag in sorted(set(groups.values())):
            options = [k for k in g ^ p if groups.get(k) == tag]
            if options:
                chosen[tag] = min(
                    options,
                    key=lambda k: hashlib.sha256(
                        json.dumps([rid, k]).encode()
                    ).digest(),
                )
        cache = {}
        ref = samples(clean_pattern)

        try:
            _, edit_graph = decode(
                json.dumps(substituted_target(json.loads(truth), geo["stitches"], gs)),
                d["geometry_text"],
            )
        except (ValueError, IndexError, KeyError, TypeError):
            edit_graph = None
        result = {}
        for tag, k in chosen.items():
            out = {
                "pair": k,
                "generator_flag": k in g,
                "panel_flag": k in p,
                "arms": {},
            }
            decl = true[k][0]
            edit_cache = {}
            for name, trigs in (
                ("generator", g),
                ("panel", p),
                ("generator_with_panel_target", substitute(g, k, p)),
                ("panel_with_generator_target", substitute(p, k, g)),
            ):
                q, ok, full, err, degen = candidate(
                    trigs, raw, geo, models, oracle, ref, cache
                )
                if name in ("generator", "panel"):
                    arm = "generator" if name == "generator" else "named_edges"
                    expected = json.loads(
                        (a.drapes / sid / arm / "export.json").read_text()
                    )["mae"]
                    if abs(expected - err) > 1e-8:
                        raise ValueError("Different outline than native export")
                row = {
                    "target_pass": k in ok,
                    "whole_program": full,
                    "new_seam_failures": len(valid - ok),
                    "mae_mm": err,
                    "degenerate": degen,
                }
                if tag == "newly_failed_gather":
                    case = {"long": decl[1], "short": decl[2]}
                    if edit_graph is None:
                        row["edit_failure"] = "missing or ambiguous predicted graph"
                    elif frozenset(trigs) in edit_cache:
                        row.update(edit_cache[frozenset(trigs)])
                    else:
                        try:
                            edits = {
                                "edit": grade_edit(
                                    q, edit_graph, oracle, raw, case, decl[3]
                                )
                            }
                        except (
                            ValueError,
                            RuntimeError,
                            KeyError,
                            IndexError,
                            ArithmeticError,
                            TypeError,
                        ) as exc:
                            edits = {"edit_failure": repr(exc)}
                        edit_cache[frozenset(trigs)] = edits
                        row.update(edits)
                out["arms"][name] = row
            result[tag] = out
        record_json(dest, {"id": rid, "protocol": protocol, "selected": result})
    record_json(
        a.out / "roster.json",
        {
            "ids": sorted(ids),
            "study": "one hash-selected discordant seam per garment and stratum",
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for n in (
        "drapes",
        "clean",
        "damaged",
        "generator",
        "named-edges",
        "weights",
        "out",
    ):
        ap.add_argument("--" + n, type=Path, required=True)
    run(ap.parse_args())

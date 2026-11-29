"""Compare target-masked and bilateral gather amounts under the identical frozen endpoint repair."""

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from evaluate_contextual_seam_lengths import selected_rows
from infer_shared_construction_factors import oriented_lengths, view_identity
from learn_paired_panel_repairs import bounded_step, features, load
from prepare_recovered_drapes import record_json
from repair_single_endpoint import choices, guarded_proposal
from score_repair_geometry import samples
from sewable.core.constraints import GATHER_MIN


def opposite(name):
    tokens = name.split("_")
    positions = [i for i, token in enumerate(tokens) if token in ("left", "right")]
    if len(positions) != 1:
        return None
    i = positions[0]
    tokens[i] = "right" if tokens[i] == "left" else "left"
    return "_".join(tokens)


def counterparts(lengths):
    by_panels = defaultdict(list)
    for edge in lengths:
        by_panels[edge[0][0], edge[1][0]].append(edge)

    def match(edge):
        names = tuple(opposite(e[0]) for e in edge)
        if None in names or set(names) & {e[0] for e in edge}:
            return None
        candidates = by_panels.get(names, [])
        exact = tuple((n, e[1]) for n, e in zip(names, edge, strict=True))
        if exact in candidates:
            return exact
        return candidates[0] if len(candidates) == 1 else None

    matched = {}
    for edge in lengths:
        peer = match(edge)
        if peer and match(peer) == edge:
            matched[edge] = peer
    return matched


def sleeve_halves(geo, labels):
    """Estimate a sleeve-cap ratio from the other half of the same armhole."""
    groups = defaultdict(list)
    for a, b, _, x, y in geo["stitches"]:
        for left, right, la, lb in ((a, b, x, y), (b, a, y, x)):
            for side in ("left", "right"):
                for half in ("f", "b"):
                    if (left[0], right[0]) == (
                        f"{side}_sleeve_{half}",
                        f"{side}_{half}torso",
                    ):
                        edge = tuple(left), tuple(right)
                        cs = labels.get(pair(*edge), [])
                        c = cs[0] if len(cs) == 1 else []
                        declared = c[3] if c[:3] == ["gather", left, right] else None
                        groups[side, half].append((edge, la, lb, declared))
    updates = {"sleeve_half_geometry": {}, "sleeve_half_prediction": {}}
    for (side, half), targets in groups.items():
        peers = groups.get((side, "b" if half == "f" else "f"), [])
        if not peers or any(not c or min(x, y) <= 0 for _, x, y, c in peers):
            continue
        total = sum(y for _, _, y, _ in peers)
        geometric = sum(x for _, x, _, _ in peers) / total
        predicted = sum(y * c for _, _, y, c in peers) / total
        for edge, _, _, declared in targets:
            if declared and geometric >= 1 + GATHER_MIN:
                updates["sleeve_half_geometry"][edge] = round(geometric, 4)
                updates["sleeve_half_prediction"][edge] = round(predicted, 4)
    return updates


def corroborated_sleeve(geo, labels):
    """Support the opposite-side estimate with a separately sewn half of the target sleeve."""
    local = sleeve_halves(geo, labels)["sleeve_half_geometry"]
    lengths = oriented_lengths(geo)
    peers = counterparts(lengths)
    updates = {}
    for target, same_side in local.items():
        peer = peers.get(target)
        if peer is None:
            continue
        dc = labels.get(pair(*peer), [])
        if len(dc) != 1 or dc[0][:3] != ["gather", list(peer[0]), list(peer[1])]:
            continue
        la, lb = lengths[peer]
        if min(la, lb) <= 0:
            continue
        # Both tests are in sewn millimetres at the scale of the opposite seam.
        direct = la / lb
        matching = [
            v
            for v in (direct, local.get(peer))
            if v is not None
            and v >= 1 + GATHER_MIN
            and abs(lb * v / same_side - lb) <= 3
        ]
        if matching:
            updates[target] = round(float(np.median([same_side, *matching])), 4)
    return updates


def bilateral(geo, labels, models):
    lengths = oriented_lengths(geo)
    peers = counterparts(lengths)
    motion = {}
    panels = {p["name"]: p for p in geo["panels"]}
    for name, key, _, x, n in features(geo, {}):
        if key not in models:
            continue
        field = bounded_step(x[:n], models[key]["geometry"])
        p = panels[name]
        size = len(p["verts"])
        ends = p.get("ep", [(i, (i + 1) % size) for i in range(size)])
        for i, indices in enumerate(ends):
            motion[name, i] = max(np.linalg.norm(field[v]) for v in indices)
    updates = defaultdict(dict)
    for edge, peer in peers.items():
        cs, ds = labels.get(pair(*edge), []), labels.get(pair(*peer), [])
        if len(cs) != 1 or len(ds) != 1:
            continue
        c, d = cs[0], ds[0]
        if (
            c[0] != "gather"
            or d[0] != "gather"
            or tuple(c[1]) != edge[0]
            or tuple(d[1]) != peer[0]
        ):
            continue
        la, lb = lengths[peer]
        if lb <= 0 or la / lb < 1 + GATHER_MIN:
            continue
        ratio = round(la / lb, 4)
        updates["peer_geometry"][edge] = ratio
        updates["peer_prediction"][edge] = d[3]
        if all(e in motion for e in (*edge, *peer)) and max(
            motion[e] for e in edge
        ) > max(motion[e] for e in peer):
            updates["quieter_peer"][edge] = ratio
    return updates


def repair_from_peer_amount(raw, geo, labels, models, original_repair, source):
    if np.max(np.linalg.norm(samples(original_repair) - samples(raw), axis=1)) <= 1:
        return original_repair
    if source == "quieter_peer":
        estimates = bilateral(geo, labels, models)[source]
    elif source == "sleeve_half_geometry":
        estimates = sleeve_halves(geo, labels)[source]
    else:
        raise ValueError("Unknown contextual gather source")
    revised = copy.deepcopy(labels)
    for edge, ratio in estimates.items():
        revised[pair(*edge)][0][3] = ratio
    opts = choices(raw, geo, revised, models, 10, with_keys=True)
    pattern, _ = guarded_proposal(raw, opts, revised, True)
    return pattern


def run(a):
    from attribute_repair_support import valid_seams
    from measure_secondary_gather_edit import decode

    parent = json.loads((a.archive / "protocol.json").read_text())
    full = set(json.loads(a.roster.read_text())["ids"])
    clean, data, pred = (
        selected_rows(p, None, full) for p in (a.clean, a.damaged, a.predictions)
    )
    models, _ = load(a.weights)
    identity = hashlib.sha256(
        json.dumps([(k, r["text"]) for k, r in sorted(pred.items())]).encode()
    ).hexdigest()
    if (
        identity != parent["predictions"]
        or view_identity(clean) != parent["clean"]
        or view_identity(data) != parent["damage"]
        or hashlib.sha256(a.weights.read_bytes()).hexdigest() != parent["weights"]
    ):
        raise ValueError("Frozen inputs differ")
    fit = json.loads((a.masked / "fit.json").read_text()) if a.masked else None
    if fit and any(fit[k] != parent[k] for k in ("clean", "damage", "predictions")):
        raise ValueError("Incompatible masked estimates")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            **parent,
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "masked_fit": fit,
            "sleeve_halves": a.sleeve_halves,
        },
    )
    for rid in parent["ids"][: a.limit]:
        fname = hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json"
        if (a.out / fname).exists():
            continue
        base = json.loads((a.archive / fname).read_text())
        cad = data[rid]["geometry_text"]
        truth = clean[rid]["messages"][-1]["content"][0]["text"]
        if data[rid]["messages"][-1] != clean[rid]["messages"][-1]:
            raise ValueError("Mismatched construction programs")
        raw, graph = decode(truth, cad)
        pristine, _ = decode(truth, clean[rid]["geometry_text"])
        initial, _ = valid_seams(raw, graph)
        original, _ = valid_seams(pristine, graph)
        target = relations(truth)
        labels = relations(pred[rid]["text"])
        broken = {
            k: {
                e
                for e in original - initial
                if len(target.get(e, [])) == 1 and target[e][0][0] == k
            }
            for k in ("gather", "seam_equal")
        }
        if {k: len(v) for k, v in broken.items()} != base["broken"]:
            raise ValueError("Different reference failures")
        geo = json.loads(cad)
        if a.sleeve_halves:
            updates = sleeve_halves(geo, labels)
            armnames = list(updates)
        else:
            updates = bilateral(geo, labels, models)
            armnames = ["peer_geometry", "peer_prediction", "quieter_peer"]
        if a.masked:
            armnames += ["shape", "prior", "gated"]
            rows = json.loads((a.masked / fname).read_text())
            if rows["id"] != rid:
                raise ValueError("Masked garment ID mismatch")
            for left, right, values in rows["updates"]:
                for k, v in values.items():
                    updates[k][tuple(left), tuple(right)] = v
        coords = samples(pristine)
        steady = np.linalg.norm(coords - samples(raw), axis=1) <= 1e-6
        arms = {"original": base["arms"]["generator_guarded_positive"]}
        traces = {}
        cache = {(): arms["original"]}
        for arm in armnames:
            revised = copy.deepcopy(labels)
            changes = []
            trace = Counter()
            for edge, ratio in sorted(updates[arm].items()):
                k = pair(*edge)
                c = revised[k][0]
                if c[3] == ratio:
                    continue
                if (
                    c[:3] == ["gather", list(edge[0]), list(edge[1])]
                    and len(revised[k]) == 1
                ):
                    if len(target.get(k, [])) == 1 and target[k][0][:3] == c[:3]:
                        la, lb = (pristine.edge(e).length() for e in edge)
                        before, after = (abs(la / v - lb) <= 3 for v in (c[3], ratio))
                        trace["clean_fit_gained"] += int(after and not before)
                        trace["clean_fit_lost"] += int(before and not after)
                    changes.append((edge, ratio))
                    c[3] = ratio
                else:
                    raise ValueError("Estimate did not preserve relation")
            signature = tuple(changes)
            if signature not in cache:
                opts = choices(raw, geo, revised, models, 10, with_keys=True)
                q, fallback = guarded_proposal(raw, opts, revised, True)
                valid, _ = valid_seams(q, graph)
                delta = np.linalg.norm(samples(q) - coords, axis=1)
                cache[signature] = {
                    "mae": float(delta.mean()),
                    "fallback": fallback,
                    "lost": len(initial - valid),
                    "lost_valid_on_clean_and_raw": len((original & initial) - valid),
                    "untouched_over_1mm": int((delta[steady] > 1).sum()),
                    "recovered": {k: len(v & valid) for k, v in broken.items()},
                }
            arms[arm] = cache[signature]
            traces[arm] = {"changed": len(changes), **trace}
        record_json(
            a.out / fname,
            {"id": rid, "broken": base["broken"], "arms": arms, "updates": traces},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "roster", "weights", "clean", "damaged", "predictions", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--masked", type=Path)
    p.add_argument("--sleeve-halves", action="store_true")
    p.add_argument("--limit", type=int)
    run(p.parse_args())

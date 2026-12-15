"""Oracle coverage of discrete training amounts at a fixed predicted graph and role vector."""

import argparse
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from action_lookup import addresses
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from read_bundle_roles import emit, flip
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand


def index(data, paired, small):
    meta = read(data / "protocol.json")
    if not (
        meta["paired"] == paired
        and not meta["pilot"]
        and all(
            digest(data / k) == meta["files"][k] for k in ("program.npy", "shapes.npz")
        )
    ):
        raise ValueError("Training data")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        t = z["steps"][:, 0]
        offsets = z["offsets"]
    y = np.load(data / "program.npy", allow_pickle=False)
    if len(offsets) != 10001 or len(y) != len(t) or offsets[0] or offsets[-1] != len(y):
        raise ValueError("Missing stream")
    vector, site, local = defaultdict(list), defaultdict(set), defaultdict(set)
    for i, (a, b) in enumerate(pairwise(offsets[:129] if small else offsets), 1):
        key, _, slots = addresses(t[a:b].tolist())
        roles = {}
        amounts = {}
        for pos, side, ctx in slots:
            k, v = y[a + pos]
            role = flip(int(k), side)
            roles[pos] = role
            if role:
                x = emit((role, float(v)), 0)[2]
                amounts[pos] = x
                site[key, pos, role].add(x)
                local[ctx, role].add(x)
        if len(roles) != len(slots):
            raise ValueError("Repeated training opening")
        vector[key, tuple(sorted(roles.items()))].append((i, amounts))
    return vector, site, local


def measure(sites, rows):
    jointly = {i for i, _ in rows}
    results = {"available": int(bool(rows))}
    proof = []
    for pos, stats in sites.items():
        kind, goal, length, stream, local, model = stats

        def valid(x, goal=goal, length=length, kind=kind):
            return abs(x - goal) * length / (goal + int(kind == "ease")) <= 3

        matches = {i for i, d in rows if valid(d[pos])}
        jointly &= matches
        if not stream <= local or not all(d[pos] in stream for _, d in rows):
            raise ValueError("Coverage not nested")
        proof.append(
            {
                "pos": pos,
                "model": valid(model),
                "vector_site": bool(matches),
                "stream": any(map(valid, stream)),
                "local": any(map(valid, local)),
                "gather": int(kind == "gather"),
                "nonmodal": int(kind == "gather" and abs(goal - 1.1) > 1e-6),
                "distinct": len(local),
                "hits": len(matches),
            }
        )
    results.update(
        vector=int(bool(jointly)),
        vector_site=int(bool(rows) and all(t["vector_site"] for t in proof)),
    )
    for field in ("stream", "local", "model"):
        results[field] = int(all(t[field] for t in proof))
    results["hybrid"] = int(all(t["model"] or t["local"] for t in proof))
    results["failed_requests"] = sum(not t["model"] for t in proof)
    results["unsupported_requests"] = sum(not (t["model"] or t["local"]) for t in proof)
    results["unsupported_other"] = sum(
        t["nonmodal"] and not (t["local"] or t["model"]) for t in proof
    )
    if (
        not results["vector"]
        <= results["vector_site"]
        <= results["stream"]
        <= results["local"]
        <= results["hybrid"]
    ):
        raise ValueError("Non-nested hit")
    return results, {
        "compatible": len(rows),
        "witness": min(jointly, default=None),
        "seams": proof,
    }


def assess(bank, ref, actions, entry, c):
    vector, site, local = bank
    labels = expected(*reference(ref))
    obj = entry["drawing"]["geometry"]
    codes = entry["codes"]["predicted"]
    ops = expand(obj, codes)
    key, links, slots = addresses(actions)
    if compact(links) != compact(obj["stitches"]):
        raise ValueError("Wrong order")
    sites = {}
    roles = {}
    for link, slot, op, code, t in zip(
        links, slots, ops, codes, c["trace"], strict=True
    ):
        pos, side, ctx = slot
        role = 0 if not code else flip((1 if code[0] == "ease" else 3) + code[1], side)
        roles[pos] = role
        ga, gb = t["gt"]
        kind, donor, value, length = labels[pair(ga, gb)]
        direction = tuple(link[0] if tuple(ga) == donor else link[1])
        if not agreement(kind, value, length, op, direction).get("side"):
            raise ValueError("Not role-correct")
        if role:
            sites[pos] = (
                kind,
                value,
                length,
                site.get((key, pos, role), set()),
                local.get((ctx, role), set()),
                op[3],
            )
    result, proof = measure(sites, vector.get((key, tuple(sorted(roles.items()))), []))
    q = c["claims"]["predicted"]
    if (
        result["model"] != q["full_rule"]
        or result["failed_requests"] != q["all_target"] - q["all_three"]
    ):
        raise ValueError("Score mismatch")
    return result, proof


def run(data, paired, refs, root, out, first):
    def fetch(k, script):
        return inputs(root / k, "all", script)

    dm, df = fetch("draw", "draw_boundary_bundles")
    cm, cf = fetch("claims", "score_bundle_claims")
    rm, rf = fetch("roles", "read_bundle_roles")
    bm, bf = fetch("blind", "decode_boundary_bundles")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and cm["refs"] == digest(refs)
        and cm["roles"] == digest(root / "roles/all/done.json")
        and rm["draw"] == digest(root / "draw/all/done.json")
        and dm["paired"] == bm["paired"] == digest(paired / "paired.json")
        and dm["decoded"] == digest(root / "blind/protocol.json")
        and read(root / "fit/protocol.json")["data"] == digest(data / "protocol.json")
    ):
        raise ValueError("Study drift")
    if first:
        index(data, dm["paired"], True)
    bank = index(data, dm["paired"], False)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "action_lookup",
                    "read_bundle_roles",
                    "score_coupled_images",
                    "draw_port_stream",
                    "score_stitch_program",
                    "score_rule_recovery",
                    "panel_interfaces",
                )
            ),
            "data": digest(data / "protocol.json"),
            "claims": digest(root / "claims/all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    pilot = None if first else inputs(out, "first", "bundle_amount_support")[1]
    for i, ref in enumerate(cohort(paired, refs)[112:500], 113):
        k = f"case_{i:03d}.json"
        c = checked(root / "claims", cf, i)
        if not c["claims"]["predicted"]["full_side"]:
            continue
        d = checked(root / "draw", df, i)
        r = checked(root / "roles", rf, i)
        b = checked(root / "blind", bf, i)
        if c["roles"] != rf[k] or r["draw"] != df[k] or d["input"] != bf[k]:
            raise ValueError("Wrong row")
        result, proof = assess(
            bank,
            ref,
            b["plans"]["joint"]["actions"],
            d["entries"][d["owners"]["joint"]],
            c,
        )
        group = (
            "passed"
            if result["model"]
            else "other"
            if any(s["nonmodal"] and not s["model"] for s in proof["seams"])
            else "remaining"
        )
        row = {
            "rank": i,
            "source": stamp,
            "claims": cf[k],
            "group": group,
            "values": result,
            "proof": proof,
        }
        if pilot and k in pilot and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / k, row)
        files[k] = digest(out / k)
        rows.append(row)
        if first and len(rows) == 8:
            break
    if len(rows) != (8 if first else 104):
        raise ValueError("Missing subset")
    summary = []
    for s in ("roles", "passed", "failed", "other", "remaining"):
        g = [
            r["values"]
            for r in rows
            if s in ("roles", r["group"]) or s == "failed" and not r["values"]["model"]
        ]
        if g:
            summary.append(
                dict(support=s, n=len(g), **{k: sum(v[k] for v in g) for k in g[0]})
            )
    finish(out, "first" if first else "all", files, {"scores.csv": summary})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["data", "paired", "refs", "root", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

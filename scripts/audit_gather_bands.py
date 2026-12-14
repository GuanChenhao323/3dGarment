"""Diagnose which gather ratios can still work on complete independent correspondences."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from free_boundary_lengths import decode
from gather_band_bound import certificate, sweep
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import assess, parse_output, reference
from seam_fragments import signature
from shared_endpoint_bound import model
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import ARMS, compact


def audit(i, arm, text, truth, prior):
    rows, tr = assess(i, arm, text, *truth)
    init = tr["reference_map"]
    if not rows[0]["complete"] or init != prior["proof"]["original"]["mapping"]:
        raise ValueError("Not the original complete drawing")
    ops = tr["arms"]["declared"]["operations"]
    g = [j for j, s in enumerate(ops) if s[0] == "gather"]
    if len(g) < 2 or len({ops[j][3] for j in g}) != 1:
        return None
    p, pred, err = parse_output(text, arm)
    labels = expected(*truth)
    target = ops[g[0]][3]
    mapping = {
        pair(*s[:2]): pair(*link["gt"])
        for s, link in zip(json.loads(text)["stitches"], init, strict=True)
    }
    allowed = {}
    for j in g:
        _, _, r, length = labels[mapping[pair(*ops[j][1:3])]]
        if r != target or length <= 0:
            raise ValueError("Wrong target")
        allowed[j] = (max(1.1, r * (1 - 3 / length)), r * (1 + 3 / length))
    data = sweep(p, ops, allowed)
    data.update(intervals=list(allowed.items()), target=target, n=len(g))
    if arm == "program" and not err:
        hit = score(labels, json.loads(text)["stitches"], pred, init)
        data["roles"] = {k: hit["gather"][k] for k in ("pred", "kind", "side", "three")}
        data["predicted"] = certificate(model(p, pred))
        data["values"] = [s[3] for s in pred if s[0] == "gather"]
    for r in data["grid"]:
        if r["witness"] is not None:
            r["compatible"] = int(
                all(a <= r["probe"] <= b for a, b in allowed.values())
            )
    data["steps"] = {}
    for m in ("declared", "predicted"):
        if m not in tr["arms"]:
            continue
        v = tr["arms"][m]["operations"]
        q, step = decode(p, v, turn=True, interior=True)
        data["steps"][m] = {
            "step": step,
            "over": sum(int(residual(q, t) > 3) for t in ops),
        }
    return data


def tables(rows):
    scores = []
    bins = []
    for arm in ARMS:
        group = [r[arm] for r in rows if r[arm]]
        if not group:
            continue
        n = len(group)
        v = {"arm": arm, "n": n, "total": len(rows)}
        for k in ("reference", "semantic", "free", "predicted"):
            v[k + "_excluded"] = sum(
                r.get(k, {}).get("status") == "excluded" for r in group
            )
        for k in ("pred", "kind", "side", "three"):
            v[k] = sum(r.get("roles", {}).get(k, 0) for r in group)
        v["gathers"] = sum(r["n"] for r in group)
        v["curve_over"] = sum(r["steps"]["declared"]["over"] for r in group)
        v["any_witness"] = sum(any(t["witness"] for t in r["grid"]) for r in group)
        v["wrong_witness"] = sum(
            any(t["witness"] and not t["compatible"] for t in r["grid"]) for r in group
        )
        v["every_bin_excluded"] = sum(
            all(t["certificate"]["status"] == "excluded" for t in r["grid"])
            for r in group
        )
        scores.append(v)
        for entries in zip(*(r["grid"] for r in group), strict=True):
            first = entries[0]
            bins.append(
                {
                    "arm": arm,
                    "n": n,
                    "low_milli": round(first["lo"] * 1000),
                    "high_milli": round((first["hi"] or 0) * 1000),
                    "probe_milli": round(first["probe"] * 1000),
                    "excluded": sum(
                        t["certificate"]["status"] == "excluded" for t in entries
                    ),
                    "witness": sum(t["witness"] is not None for t in entries),
                    "semantic_witness": sum(t.get("compatible", 0) for t in entries),
                }
            )
    return {"scores.csv": scores, "strata.csv": bins} if scores else {}


def run(study, pred, grades, refs, out, first):
    part = "first" if first else "all"
    root = pred / "first" if first else pred
    meta, files = inputs(grades, part, "grade_exhausted_prefix")
    n = 8 if first else 500
    done = read(root / "graded.json")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and meta["refs"] == digest(refs)
        and done["n"] == n
        and done["protocol"] == digest(root / "grade/protocol.json")
        and read(root / "grade/protocol.json")["reference"] == meta["refs"]
    ):
        raise ValueError("Different source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "grades": digest(grades / "protocol.json"),
            "helpers": signature(
                (
                    *meta["helpers"],
                    "gather_band_bound",
                    "score_rule_recovery",
                    "free_boundary_lengths",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "audit_gather_bands")[1]
    cases = read(root / "inputs.json")["cases"]
    output = {}
    rows = []
    for i, ref in enumerate(cohort(study / "paired", refs)[:n], 1):
        name = f"case_{i:03d}.json"
        if (
            files[name] != digest(grades / name)
            or cases[i - 1]["garment_id"] != ref["garment_id"]
        ):
            raise ValueError("Changed input")
        old = read(grades / name)
        if pilot and i <= 8:
            if digest(out / name) != pilot[name]:
                raise ValueError("Stale pilot")
            r = read(out / name)
        else:
            r = {"source": stamp, "rank": i, "input": files[name]}
            for arm in ARMS:
                r[arm] = None
                if old[arm]["scores"]["original"]["complete"]:
                    batch, pos = divmod(i - 1, 8)
                    path = root / arm / f"batch_{8 * batch + 1:04d}.json"
                    if digest(path) != done["batches"][arm][batch]:
                        raise ValueError("Changed generation")
                    r[arm] = audit(
                        i, arm, read(path)["texts"][pos], reference(ref), old[arm]
                    )
            record_json(out / name, json.loads(compact(r)))
        if r["input"] != files[name] or r["source"] != stamp:
            raise ValueError("Changed prefix assessment")
        output[name] = digest(out / name)
        rows.append(r)
    finish(out, part, output, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "pred", "grades", "refs", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

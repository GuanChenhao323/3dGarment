"""Verify direction and address identity after the archived exact-target solves."""

import argparse
import json
from collections import Counter
from pathlib import Path

from direct_gather_mode import finish
from grade_generated_geometry import training_keys
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import audit
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual, solve_local
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of


def measure(item, ref, text):
    p, ops, error = parse_output(text, "program")
    gt, truth = reference(ref)
    trace = item["trace"]
    initial = trace["reference_map"]
    rows = {r["method"]: r for r in item["scores"]}
    entries = trace["arms"]
    stated = entries["declared"]["operations"]
    if (
        error
        or compact(p.to_json()) != compact(entries["raw"]["pattern"])
        or compact(ops) != compact(stated)
        or compact(entries["predicted"]) != compact(entries["declared"])
    ):
        raise ValueError("Not an exact reference replay")
    targets = expected(gt, truth)
    original = json.loads(text)["stitches"]
    out = {}
    cache = {}
    for method in ("raw", "equal", "predicted"):
        r = rows[method]
        a = entries[method]
        if not r["complete"] or r["matched"] != len(ops) or r["status"] != "ok":
            raise ValueError("Incomplete source")
        pat = a["pattern"]
        # Exported vertices are rounded. Recover the actual solver precision.
        q = solve_local(p, a["operations"]) if a["operations"] else p
        if compact(q.to_json()) != compact(pat):
            raise ValueError("Changed original projection")
        key = tuple((name, z.vertices.tobytes()) for name, z in q.panels.items())
        if key not in cache:
            post, proof = audit(q, gt, truth, initial)
            over = sum(int(residual(q, t) > 3) for t in ops)
            cache[key] = post, proof, over
        post, proof, over = cache[key]
        if any(post[k + "_ppm"] != round(r[k] * 1e6) for k in ("iou", "f1")):
            raise ValueError("Different independent rematching")
        clean = r["t2"] and not r["t1_fail"]
        perfect = int(clean and abs(r["f1"] - 1) < 1e-12)
        strict = int(clean and not over)
        stable = int(
            strict and post["same_match"] == len(ops) and post["post_directed"]
        )
        if stable > perfect:
            raise ValueError("Complete stable bijection without perfect F1")
        conf = score(targets, original, a["operations"], initial)
        if method == "predicted" and not conf["all"]["full_exact"]:
            raise ValueError("Rule mismatch despite exact input")
        out[method] = {
            "after": proof,
            "counts": {
                "n": 1,
                "links": len(ops),
                "t2": r["t2"],
                "cut_t2": int(clean),
                "perfect_cut_t2": perfect,
                "over": over,
                "directed": int(not over),
                "directed_cut_t2": strict,
                "false_direction": int(perfect and over > 0),
                "changed_identity": int(perfect and not over and not stable),
                "verified": stable,
                "correct": conf["all"]["three"],
                "joint": stable * conf["all"]["full_rule"],
            },
        }
    return out


def run(study, refs, replay, out, first):
    d = study / "paired"
    source = d / "program.val.jsonl"
    frozen = read(replay / "protocol.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or frozen["source"] != digest(source)
        or frozen["refs"] != digest(refs)
        or frozen["helpers"] != signature(frozen["helpers"])
        or frozen["metrics"] != digest(Path("sewable/eval/metrics.py"))
        or frozen["transfer"] != digest(Path("sewable/eval/sewability.py"))
        or digest(d / "paired.json") != read(study / "verified.json")["paired"]
    ):
        raise ValueError("Changed calibration")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "input": digest(replay / "protocol.json"),
            "paired": digest(d / "paired.json"),
            "helpers": signature(
                (
                    "grade_generated_geometry",
                    "rematch_coupled_images",
                    "score_rule_recovery",
                    "score_coupled_images",
                    "score_given_incidence",
                    "stitch_topology",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    with source.open() as f:
        cases = list(map(json.loads, f))
    refs_by_rank = cohort(d, refs)
    keys = training_keys(d)
    files = {}
    table = {}
    for i, (c, ref) in enumerate(zip(cases, refs_by_rank, strict=True), 1):
        if first and i > 8:
            break
        source = replay / f"target_{i:04d}.json"
        original = read(source)
        name = f"case_{i:03d}.json"
        if (
            c["split"] != "val"
            or c["garment_id"] != ref["garment_id"]
            or original["rank"] != i
            or original["design"] != c["design_id"]
        ):
            raise ValueError("Wrong replay")
        unseen = contour_key(*structure(json.loads(ref["geometry_text"]))) not in keys
        base = {
            "rank": i,
            "protocol": stamp,
            "unseen": unseen,
            "original": digest(source),
        }
        if (
            not first
            and i <= 8
            and read(out / "first/done.json")["files"][name] != digest(out / name)
        ):
            raise ValueError("Changed first records")
        if not (out / name).exists():
            data = measure(original, ref, target_of(c))
            record_json(out / name, json.loads(compact({**base, "methods": data})))
        v = read(out / name)
        if any(v[k] != x for k, x in base.items()):
            raise ValueError("Changed inputs")
        files[name] = digest(out / name)
        for support in ("all", "unseen") if unseen else ("all", "seen"):
            for method, a in v["methods"].items():
                table.setdefault((support, method), Counter()).update(a["counts"])
        if i <= 8 or i % 25 == 0:
            print(i, flush=True)
    finish(
        out,
        "first" if first else "all",
        files,
        {
            "scores.csv": [
                {"support": k, "method": m, **z} for (k, m), z in table.items()
            ]
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "refs", "replay", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

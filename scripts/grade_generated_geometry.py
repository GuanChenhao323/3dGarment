"""Replay paired development predictions and grade fixed-drawing continuations independently."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from audit_edge_capacity import STAGES, shortage, stage
from audit_sewn_order import levels
from compare_visible_repairs import pair
from continue_generated_geometry import check, prefix, sha, verify
from decode_paired_development import BATCH, SIZE, checked_batch
from predict_stitch_program import batches, collect, digest, read, record_json
from rematch_coupled_images import audit
from score_joint_runs import effect
from score_rule_recovery import expected, score
from score_stitch_program import assess, parse_output, reference, solve_local
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.eval.metrics import match_edges, match_panels
from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of


def capacity(p, gt, ev):
    active = Counter(x[0] for s in gt.stitches for x in (s.a, s.b))
    sizes = {k: len(v.edges) for k, v in p.panels.items()}
    missing, slots = shortage(sizes.values(), active.values())
    panels = {b: a for a, b, _ in match_panels(p, gt)["pairs"]}
    inv = {
        (b, j): (a, i)
        for b, a in panels.items()
        for i, j in match_edges(p.panels[a], gt.panels[b]).items()
    }
    new = {pair(inv[s.a], inv[s.b]) for s in gt.stitches if s.a in inv and s.b in inv}
    old = {pair(s.a, s.b) for s in p.stitches}
    deficit = any(active[b] > sizes[a] for b, a in panels.items())
    reason = stage(
        missing,
        slots,
        active.keys() <= panels.keys(),
        deficit,
        len(new) == len(gt.stitches),
        old,
        new,
    )
    if len(old & new) != ev["matched"] or (reason == "complete") != ev["complete"]:
        raise ValueError("Independent edge assignment disagrees")
    return reason


FIELDS = (
    "n_gt",
    "n_pred",
    "matched",
    "missing",
    "unmatched",
    "complete",
    "t2",
    "strict",
    "repair",
    "harm",
    "t1_fail",
)
EXTRA = (
    "over",
    "post_complete",
    "lost",
    "reassigned",
    "verified",
    "exact_verified",
    "correct",
    "ease_correct",
    "gather_correct",
    "other_correct",
    "joint",
)


def compare(rank, arm, text, truth, target):
    gt, graph = truth
    rows, trace = assess(rank, arm, text, gt, graph)
    missing = rows[0]["status"] == "generation_rejected"
    p = None if missing else parse_output(text, arm)[0]
    original = json.loads(text) if p is not None else None
    shape = structure(original) if original else None
    detail = levels(shape, target)
    reason = capacity(p, gt, rows[0]) if p else "rejected"
    labels = expected(gt, graph)
    results = {}
    counts = Counter(t[0] for t in labels.values())
    other = sum(t[0] == "gather" and abs(t[2] - 1.1) > 1e-6 for t in labels.values())
    for r in rows:
        method = r["method"]
        valid = r["status"] in ("ok", "no_match")
        z = {k: r[k] for k in FIELDS}
        z.update(
            {
                k: int(r["status"] == k)
                for k in (
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                    "no_match",
                    "ok",
                )
            }
        )
        z.update(iou_ppm=round(r["iou"] * 1e6), f1_ppm=round(r["f1"] * 1e6))
        z.update(dict.fromkeys(EXTRA, 0))
        z.update(
            cd_n=int(r["cd_mm"] is not None),
            cd_um=round((r["cd_mm"] or 0) * 1000),
            target_gather=counts["gather"],
            target_ease=counts["ease"],
            target_other=other,
            proposed_gather=0,
            proposed_ease=0,
            unmatched_gather=0,
            matched_ease=0,
            matched_gather=0,
            matched_other=0,
        )
        results[method] = z
        if not valid:
            continue
        state = trace["arms"][method]
        ops = state["operations"]
        q = solve_local(p, ops) if ops else p
        if compact(q.to_json()) != compact(state["pattern"]):
            raise ValueError("Non-reproducible solve")
        init = trace["reference_map"]
        post, after = audit(q, gt, graph, init)
        if any(post[k] != z[k] for k in ("iou_ppm", "f1_ppm")):
            raise ValueError("Rematched fidelity changed")
        state["after"] = after
        oracle = trace["arms"]["declared"]["operations"]
        matched = {pair(*op[1:3]) for op in oracle}
        z.update(
            matched_ease=sum(t[0] == "ease" for t in oracle),
            matched_gather=sum(t[0] == "gather" for t in oracle),
            matched_other=sum(
                t[0] == "gather" and abs(t[3] - 1.1) > 1e-6 for t in oracle
            ),
        )
        over = sum(int(residual(q, t) > 3) for t in oracle)
        verified = int(
            r["strict"]
            and not r["t1_fail"]
            and not over
            and post["post_directed"]
            and post["same_match"] == r["matched"]
        )
        z.update(
            over=over, verified=verified, exact_verified=verified * detail["exact"]
        )
        z.update({k: post[k] for k in ("post_complete", "lost", "reassigned")})
        if method != "raw":
            conf = score(labels, original["stitches"], ops, init)
            if conf["all"]["match"] != r["matched"]:
                raise ValueError("Changed reference count")
            z.update(
                proposed_gather=conf["gather"]["pred"],
                proposed_ease=conf["ease"]["pred"],
                unmatched_gather=sum(
                    op[0] == "gather" and pair(*op[1:3]) not in matched for op in ops
                ),
                correct=conf["all"]["three"],
                ease_correct=conf["ease"]["three"],
                gather_correct=conf["gather"]["three"],
                other_correct=conf["other_gather"]["three"],
                joint=verified * conf["all"]["full_rule"],
            )
            if method == "declared" and z["correct"] != z["matched"]:
                raise ValueError("Declared mapping failed")
    return {
        "rows": rows,
        "trace": trace,
        "scores": results,
        "structure": detail,
        "stage": reason,
    }


def one(rank, ref, a, b, continuation):
    truth = reference(ref)
    target = structure(json.loads(ref["geometry_text"]))
    left = compare(rank, "geometry", a, truth, target)
    right = compare(rank, "program", b, truth, target)
    arms = {"geometry": left, "program": right}
    if continuation is not None:
        check(a, continuation)
        text = (
            prefix(a) + continuation["suffix"]
            if continuation["status"] == "complete"
            else a
        )
        c = compare(rank, "program", text, truth, target)
        for key in ("raw", "equal", "declared"):
            if c["scores"][key] != left["scores"][key]:
                raise ValueError("Changed starting pattern")
        if (
            c["trace"].get("reference_map") != left["trace"].get("reference_map")
            or c["structure"] != left["structure"]
            or c["stage"] != left["stage"]
        ):
            raise ValueError("Changed address map")
        arms["continued"] = c
    return arms


def training_keys(d):
    path = d / "geometry.train.jsonl"
    if digest(path) != read(d / "paired.json")["train"]["geometry"]["sha256"]:
        raise ValueError("Modified training split")
    unique = set()
    with path.open() as src:
        for line in src:
            r = json.loads(line)
            if r["split"] != "train":
                raise ValueError("Non-training record")
            unique.add(contour_key(*structure(json.loads(target_of(r)))))
    return unique


def summarize(records):
    results, limits, tests = [], [], []
    for support, rows in (
        ("all", records),
        ("unseen", [r for r in records if r["unseen"]]),
    ):
        if not rows:
            continue
        by = {}
        for arm in rows[0]["arms"]:
            data = [r["arms"][arm] for r in rows]
            if arm != "continued":
                vals = {
                    k: sum(r["structure"][k] for r in data)
                    for k in data[0]["structure"]
                }
                counts = Counter(r["stage"] for r in data)
                limits.append(
                    {
                        "support": support,
                        "arm": arm,
                        "n": len(rows),
                        **vals,
                        **{k: counts[k] for k in STAGES},
                    }
                )
            for m in data[0]["scores"]:
                if arm == "continued" and m != "predicted":
                    continue
                label = arm + "_" + m
                by[label] = seq = [r["scores"][m] for r in data]
                z = {k: sum(r[k] for r in seq) for k in seq[0]}
                for k in ("iou_ppm", "f1_ppm"):
                    z[k] = round(z[k] / len(rows))
                z["cd_um"] = round(z["cd_um"] / z["cd_n"]) if z["cd_n"] else ""
                results.append(
                    {"support": support, "method": label, "n": len(rows), **z}
                )
        if len(records) < SIZE:
            continue
        for m, controls in (
            (
                "program_predicted",
                (
                    "geometry_raw",
                    "geometry_equal",
                    "program_raw",
                    "program_equal",
                    "program_declared",
                ),
            ),
            (
                "continued_predicted",
                (
                    "geometry_raw",
                    "geometry_equal",
                    "geometry_declared",
                    "program_predicted",
                ),
            ),
        ):
            if m not in by:
                continue
            for baseline in controls:
                metrics = [
                    "t2",
                    "strict",
                    "verified",
                    "exact_verified",
                    "iou_ppm",
                    "f1_ppm",
                ]
                if not baseline.endswith("_raw"):
                    metrics += [
                        "correct",
                        "gather_correct",
                        "other_correct",
                        "ease_correct",
                        "joint",
                    ]
                delta = np.array(
                    [
                        [
                            (a[k] - b[k]) / (1e6 if k.endswith("_ppm") else 1)
                            for k in metrics
                        ]
                        for a, b in zip(by[m], by[baseline], strict=True)
                    ]
                )
                for key, x, ci in zip(metrics, delta.T, interval(delta), strict=True):
                    tests.append(effect(support, m, baseline, key, x, ci))
    return {"scores": results, "capacity": limits, "contrasts": tests}


def run(study, pred, refs, out, fits=None, bridge=None, n=BATCH):
    short = fits is None
    if not out.resolve().is_relative_to(Path.home().resolve()) or (
        short and n != BATCH
    ):
        raise ValueError("Use private output and the correct cohort")
    protocol, cases, left, _, _ = verify(study, pred, fits, short)
    manifest = read(pred / "inputs.json")
    spec, right = collect(pred, "program", manifest)
    for group in batches(cases, spec["batch"]):
        checked_batch(
            group,
            "program",
            read(pred / "program" / f"batch_{group[0]['rank']:04d}.json"),
        )
    grade = (pred.parent if short else pred) / "grade"
    seal = read(grade / "protocol.json")
    if (
        seal["reference"] != digest(refs)
        or seal["score"] != digest(Path(__file__).with_name("score_stitch_program.py"))
        or seal["transfer"] != digest(Path("sewable/eval/sewability.py"))
        or seal["solver"]
        != digest(Path(__file__).with_name("solve_local_seam_graph.py"))
        or seal["texts"] != [sha(compact(x)) for x in (left, right)]
        or any(
            seal[a] != read(pred / a / "protocol.json") for a in ("geometry", "program")
        )
    ):
        raise ValueError("Different reference or scoring method")
    with (grade / "scores.csv").open(newline="") as src:
        scores = list(csv.DictReader(src))
    if len(scores) != len(cases) * 7:
        raise ValueError("Missing base scores")
    answers = [None] * n
    extra = None
    if bridge:
        base = read(bridge / "protocol.json")
        done = read(bridge / ("first.json" if n == BATCH else "all.json"))
        extra = digest(bridge / "protocol.json")
        if (
            done["protocol"] != extra
            or any(base[k] != v for k, v in protocol.items())
            or len(done["files"]) != n
        ):
            raise ValueError("Wrong source drawings")
        for j in range(n):
            path = bridge / f"case_{j + 1:03d}.json"
            item = read(path)
            if (
                done["files"][path.name] != digest(path)
                or item["rank"] != j + 1
                or item["protocol"] != extra
            ):
                raise ValueError("Changed answer")
            answers[j] = item["response"]
    d = study / ("smoke" if short else "paired")
    if manifest["source"] != digest(d / "geometry.val.jsonl"):
        raise ValueError("Wrong validation list")
    with (d / "geometry.val.jsonl").open() as src:
        source = [json.loads(s) for s in src]
    if short:
        # The constrained smoke trial decoded only the first eight of 32 images.
        source = source[:BATCH]
    if len(cases) != len(source) or any(
        r["split"] != "val"
        or any(r[k] != c[k] for k in ("images", "garment_id", "design_id"))
        for r, c in zip(source, cases, strict=True)
    ):
        raise ValueError("Source order changed")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "source": protocol,
            "bridge": extra,
            "base": digest(grade / "protocol.json"),
            "scores": digest(grade / "scores.csv"),
            "helpers": signature(
                (
                    "grade_generated_geometry",
                    "audit_edge_capacity",
                    "audit_sewn_order",
                    "rematch_coupled_images",
                    "score_rule_recovery",
                    "solve_local_seam_graph",
                    "stitch_topology",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    wanted = {c["garment_id"] for c in cases[:n]}
    with refs.open() as src:
        group = [r for r in map(json.loads, src) if r["garment_id"] in wanted]
    lookup = {r["garment_id"]: r for r in group}
    if len(group) != n or len(lookup) != n:
        raise ValueError("Wrong reference list")
    seen = training_keys(d)
    records = []
    files = {}
    pilot = read(out / "first.json") if n > BATCH else None
    for i, c in enumerate(cases[:n], 1):
        f = out / f"case_{i:03d}.json"
        ref = lookup[c["garment_id"]]
        if ref["split"] != "val" or any(
            ref[k] != c[k] for k in ("images", "design_id")
        ):
            raise ValueError("Changed reference")
        key = contour_key(*structure(json.loads(ref["geometry_text"])))
        if (
            pilot
            and i <= BATCH
            and (stamp != pilot["protocol"] or digest(f) != pilot["files"][f.name])
        ):
            raise ValueError("Changed pilot replay")
        if not f.exists():
            arms = one(i, ref, left[i - 1], right[i - 1], answers[i - 1])
            record_json(
                f,
                json.loads(
                    compact(
                        {
                            "rank": i,
                            "protocol": stamp,
                            "unseen": key not in seen,
                            "arms": arms,
                        }
                    )
                ),
            )
        r = read(f)
        if r["rank"] != i or r["protocol"] != stamp or r["unseen"] != (key not in seen):
            raise ValueError("Wrong rank")
        for a in ("geometry", "program"):
            for row in r["arms"][a]["rows"]:
                frozen = next(
                    x
                    for x in scores
                    if int(x["rank"]) == i
                    and x["arm"] == a
                    and x["method"] == row["method"]
                )
                if {k: "" if v is None else str(v) for k, v in row.items()} != frozen:
                    raise ValueError("Different original score")
        files[f.name] = digest(f)
        for seq in r["arms"].values():
            del seq["trace"]
        records.append(r)
        if i <= 8 or i % 25 == 0:
            print(i, flush=True)
    sub = "first" if n == BATCH else "all"
    (out / sub).mkdir(exist_ok=True)
    for k, rows in summarize(records).items():
        if not rows:
            continue
        f = out / sub / (k + ".csv")
        with f.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        files[sub + "/" + f.name] = digest(f)
    record_json(out / (sub + ".json"), {"protocol": stamp, "files": files})
    print("complete", n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "pred", "refs", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--fits", type=Path)
    ap.add_argument("--bridge", type=Path)
    ap.add_argument("--n", type=int, choices=(BATCH, SIZE), default=BATCH)
    run(**vars(ap.parse_args()))

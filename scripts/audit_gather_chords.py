"""Join sealed 8B reference interventions, test necessary motion and grade new witnesses."""

import argparse
from pathlib import Path

from bound_paired_assignments import LOOK
from check_plan_evidence import render
from compare_paired_readers import reason
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_program_numbers import EXCHANGE
from paired_controls import references
from paired_program_peers import archive
from predict_stitch_program import digest
from rematch_coupled_images import audit
from score_coupled_images import displacement
from score_rule_recovery import expected
from score_stitch_program import checked as check
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from select_by_draft import ARMS, predictions
from solve_chord_cones import CAPS, intervals, scaffold, solve
from solve_local_seam_graph import residual
from trace_redraft_gains import classify

from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact

PLAN = Path("docs/gather-chord-reach.md")
BOUNDS = "9c647140844f05094da47d2fcad1984b037e8c0a7e3c631c0d33cf47b311a8a4"
ALERTS = "4220d4921586cc0226b767341c8bc40c337b373c2998175089f468c26fd44030"
ORIGIN = "eb7fea5e81aed93217c0091bc8fe979981a7e115b48227d32ca196301cea8a66"
METRICS = ("verified", "directed", "t2", "t1_fail", "stable", "iou_ppm", "f1_ppm")


def evaluate(q, truth, grade, initial, ops):
    report, _, seen = check(q, grade)
    after, evidence = audit(q, *truth, initial)
    if seen != {pair(s.a, s.b) for s in q.stitches}:
        raise ValueError("Incomplete seam checks")
    passed = int(t2_from_report(report))
    cut = int(report["summary"]["T1"]["status"] == "fail")
    bad = sum(int(residual(q, x) > 3) for x in ops)
    stable = int(after["same_match"] == len(ops) and after["post_directed"])
    ok = int(passed and not cut and not bad and stable)
    return {
        "verified": ok,
        "directed": int(not bad),
        "over": bad,
        "t2": passed,
        "t1_fail": cut,
        "stable": stable,
        "iou_ppm": after["iou_ppm"],
        "f1_ppm": after["f1_ppm"],
    }, evidence


def one(text, arm, truth, lookup, bounds, alerts, exchange, clean):
    lookup_key = arm + ("_emitted" if arm == "program" else "_procedure")
    info = lookup["results"][lookup_key]
    base = bounds["counts"][arm]
    if (
        base["complete"] != info["complete"]
        or bool(exchange) != bool(base["complete"])
        or base["rejected"] != info["generation_rejected"]
    ):
        raise ValueError("Different support")
    out = {
        "complete": base["complete"],
        "rejected": base["rejected"],
        "no_match": info["no_match"],
        "predicted": info["verified"],
    }
    if not exchange:
        return out
    p = parse_output(text, arm)[0]
    grade, transfer = intent_transfer(p, *truth)
    initial = transfer["per_stitch"]
    ops = matched_ops(grade)
    record = exchange["proof"]["declared"]
    if "owner" in record:
        record = exchange["proof"][record["owner"]]
    if (
        transfer["n_declared"]
        or initial != lookup["proof"][arm]["initial"]
        or not 0 < len(ops) == len(p.stitches) == len(truth[0].stitches)
        or not compact(ops)
        == compact(record["ops"])
        == compact(bounds["proof"][arm]["operations"])
    ):
        raise ValueError("Unexpected rule transfer")
    q = p.copy()
    for name, v in q.panels.items():
        v.vertices[:] = record["vertices"][name]
        v.sync_edges()
    old, _ = evaluate(q, truth, grade, initial, ops)
    prev = exchange["scores"]["declared"]
    if (
        any(prev[k] != v for k, v in old.items())
        or prev["failed"]
        or old["over"] != base["single_bad"]
        or displacement(p, q) > 10.00001
        or clean != alerts["results"][lookup_key]["source_clean"]
    ):
        raise ValueError("Changed declared solution")
    out.update(
        old=old,
        reason=reason(prev),
        excluded=base["excluded"],
        recovered=base["recovered"],
        unresolved=base["unresolved"],
        initial_motion=round(displacement(p, q) * 1000),
    )
    try:
        _, edges = scaffold(p)
    except ValueError as e:
        if str(e) != "Zero chord":
            raise
        return {**out, "status": "zero"}
    out["blocks"] = {str(cap): intervals(edges, ops, cap) for cap in CAPS}
    trial, status, motion, path = solve(p, ops)
    out.update(status=status, path=path)
    if trial is not None:
        if abs(displacement(p, trial) - motion) > 1e-6:
            raise ValueError("Movement mismatch")
        score, evidence = evaluate(trial, truth, grade, initial, ops)
        if not score["directed"] or any(
            out["blocks"][str(c)] and motion <= c + 1e-7 for c in CAPS
        ):
            raise ValueError("Witness contradicts bound")
        out.update(
            new=score,
            motion=motion,
            post=evidence,
            vertices={k: v.vertices.tolist() for k, v in trial.panels.items()},
        )
    return out


def eligible(z, cap):
    return "new" in z and z["motion"] <= cap + 1e-7


def review(rows, arm, cap):
    data = [r["arms"][arm] for r in rows]
    full = [z for z in data if z["complete"]]
    blocks = [z.get("blocks", {}).get(str(cap), []) for z in full]
    moves = [z for z in full if eligible(z, cap)]
    picks = [(z["new"] if eligible(z, cap) else z["old"]) for z in full]
    out = {
        "arm": arm,
        "cap": cap,
        "n": len(rows),
        "rejected": sum(z["rejected"] for z in data),
        "no_match": sum(z["no_match"] for z in data),
        "complete": len(full),
        "partial": sum(not z["complete"] and not z["rejected"] for z in data),
        "predicted": sum(z["predicted"] for z in data),
        "prior_blocked": sum(z["excluded"] for z in full),
        "prior_recovered": sum(z["recovered"] for z in full),
        "prior_unknown": sum(z["unresolved"] for z in full),
        "blocked": sum(bool(b) for b in blocks),
        "witness": len(moves),
        "open": len(full) - len(moves) - sum(bool(b) for b in blocks),
        "witness_verified": sum(z["new"]["verified"] for z in moves),
        "gains": sum(z["new"]["verified"] > z["old"]["verified"] for z in moves),
        "losses": sum(z["new"]["verified"] < z["old"]["verified"] for z in moves),
    }
    for status in ("zero", "numeric", "iterations", "restricted"):
        out[status] = sum(z["status"] == status for z in full)
    for key in METRICS:
        for name, values in (("old_", [z["old"] for z in full]), ("", picks)):
            total = sum(v[key] for v in values)
            out[name + key] = (
                round(total / len(full)) if key.endswith("_ppm") else total
            )
    return out


def union(rows, cap):
    by_image = [[z for z in r["arms"].values() if z["complete"]] for r in rows]
    counts = []
    for full in by_image:
        prev = any(z["old"]["verified"] for z in full)
        after = any(
            (z["new"] if eligible(z, cap) else z["old"])["verified"] for z in full
        )
        counts.append(
            {
                "any_complete": bool(full),
                "both_complete": len(full) == 2,
                "predicted": any(z["predicted"] for z in full),
                "old": prev,
                "old_excluded": bool(full) and all(z["excluded"] for z in full),
                "excluded": bool(full)
                and all(z.get("blocks", {}).get(str(cap)) for z in full),
                "witness": any(eligible(z, cap) for z in full),
                "witness_verified": any(
                    eligible(z, cap) and z["new"]["verified"] for z in full
                ),
                "verified": after,
                "gain": after and not prev,
                "loss": prev and not after,
            }
        )
    return {
        "cap": cap,
        "n": len(rows),
        **{k: sum(int(c[k]) for c in counts) for k in counts[0]},
    }


def tables(all_rows):
    rows = [r for r in all_rows if r["arms"]]
    if len(rows) != 303 or len(all_rows) != 500:
        raise ValueError("Wrong cohort")
    results = []
    totals = []
    flags = []
    edges = []
    for tag, group in (("all", rows), ("clean", [r for r in rows if r["clean"]])):
        for cap in CAPS:
            arms = [review(group, a, cap) for a in ARMS]
            overall = union(group, cap)
            totals.append({"support": tag, **overall})
            for a, v in zip(ARMS, arms, strict=True):
                results.append({"support": tag, **v})
                for kind in ("seam_equal", "ease", "gather"):
                    blocks = [
                        b
                        for r in group
                        for b in r["arms"][a].get("blocks", {}).get(str(cap), [])
                        if b["kind"] == kind
                    ]
                    edges.append(
                        {
                            "support": tag,
                            "cap": cap,
                            "arm": a,
                            "kind": kind,
                            "pairs": len(blocks),
                            "a_short": sum(b["short"] == "donor" for b in blocks),
                            "b_short": sum(b["short"] == "receiver" for b in blocks),
                        }
                    )
            if tag == "all":
                if [
                    (s["complete"], s["old_verified"], s["old_directed"]) for s in arms
                ] != [(47, 15, 15), (37, 11, 12)]:
                    raise ValueError("Declaration support changed")
                gain, loss = overall["gain"], overall["loss"]
                safe = all(
                    s[k] + 5000 >= s["old_" + k]
                    for s in arms
                    for k in ("iou_ppm", "f1_ppm")
                )
                flags.append(
                    {
                        "cap": cap,
                        "gain": gain,
                        "loss": loss,
                        "preserve": int(safe),
                        "advance": int(
                            gain > loss
                            and (
                                (cap == 10 and gain >= 3)
                                or (cap in (20, 40) and gain >= 5 and safe)
                            )
                        ),
                    }
                )
    return {
        "gather_chord_scores.csv": results,
        "gather_chord_union.csv": totals,
        "gather_chord_edges.csv": edges,
        "gather_chord_gate.csv": flags,
    }


def run(val, refs, lookup, head, exchange, root, first, published):
    data, texts = predictions(val)
    sources = [
        (lookup, "grade_stitch_addresses", LOOK),
        (head / "seam_bounds", "bound_free_seams", BOUNDS),
        (head / "bound_alerts", "check_bound_signals", ALERTS),
        (exchange, "exchange_generated_instructions", EXCHANGE),
        (root / "redraft_origin", "trace_redraft_gains", ORIGIN),
    ]
    files = []
    for path, code, h in sources:
        if digest(path / "all/done.json") != h:
            raise ValueError("Different input archive")
        meta, f = inputs(path, "all", code)
        if ("refs" in meta and meta["refs"] != digest(refs)) or any(
            digest(Path("sewable", k + ".py")) != v
            for k, v in meta.get("modules", {}).items()
        ):
            raise ValueError("Changed input dependencies")
        files.append(f)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "sources": [h for _, _, h in sources],
        "refs": digest(refs),
        "helpers": signature(
            (
                "solve_chord_cones",
                "close_program_balance",
                "bound_free_seams",
                "compare_paired_readers",
                "paired_program_peers",
                "paired_controls",
                "score_coupled_images",
                "compare_vertex_transfer",
                "draw_port_stream",
                "select_by_draft",
                "rematch_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
                "solve_local_seam_graph",
                "trace_redraft_gains",
                "check_plan_evidence",
                "compare_visible_repairs",
            )
        ),
    }
    cases = data["cases"]
    targets = references(cases[:8] if first else cases, "val", refs)
    out = root / "gather_chords"

    def evaluate_row(i, name):
        sig = [f[name] for f in files]
        l, b, a, e, r = [
            checked(path, f, i) for (path, _, _), f in zip(sources, files, strict=True)
        ]
        use = r["gather"] == "nonmodal"
        if (
            b["input"] != sig[0]
            or a["input"] != sig[1]
            or use != (e["group"] == "other")
        ):
            raise ValueError("Wrong rank or support")
        if not use:
            return {"input": sig, "arms": {}}
        truth = reference(targets[cases[i - 1]["garment_id"]])
        labels = expected(*truth)
        if classify(labels) != r["gather"]:
            raise ValueError("Reference drift")
        clean = 1
        for key, (kind, u, v, _) in labels.items():
            w = next(y for y in key if tuple(y) != u)
            if (
                residual(truth[0], [kind, u, w] + ([] if kind == "seam_equal" else [v]))
                > 3
            ):
                clean = 0
        arms = {
            arm: one(
                texts[arm][i - 1],
                arm,
                truth,
                l,
                b,
                a,
                e["continued" if arm == "geometry" else arm],
                clean,
            )
            for arm in ARMS
        }
        return {"input": sig, "clean": clean, "arms": arms}

    if published:
        old, df = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, df, i) for i in range(1, 501)]
        if old != stamp or any(
            r["input"] != [f[f"case_{i:03d}.json"] for f in files]
            for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Different per-design inputs")
        if any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in tables(rows).items()
        ):
            raise ValueError("Changed results")
        print("Verified all 500 inputs, per-design checksums and tables")
        return
    rows = archive(out, stamp, first, evaluate_row, tables)
    print(
        "complete drawings",
        sum(v["complete"] for r in rows for v in r["arms"].values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "lookup", "head", "exchange", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

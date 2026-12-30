"""Grade the sealed 8B gather variants, keeping initial and recomputed matches apart."""

import argparse
from pathlib import Path

from compare_visible_repairs import pair
from grade_generated_ease import grade
from paired8_transfer import load_sources
from predict_stitch_program import digest, read
from refine_generated_ease import impose, original
from rematch_coupled_images import changes
from score_coupled_images import displacement
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual

from experiments.structure import audit_occupancy as history
from experiments.structure import refine_gather_neighbors as pred
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

store = pred.store
check = pred.check
solver = pred.solver
STUDY = "grade_gather_neighbors"
FIELDS = (
    "generation_rejected",
    "solver_failed",
    "matched",
    "complete",
    "no_match",
    "full_rule",
    "t2",
    "strict",
    "verified",
    "joint",
    "t1_fail",
    "own",
    "own_bad",
    "over",
    "lost",
    "reassigned",
    "iou_ppm",
    "f1_ppm",
)
EXTRA = (
    "changed",
    "peak_um",
    "outside",
    "drift",
    "command_gains",
    "gather_bad",
    "broken",
    "fixed",
)
KINDS = ("all", "seam_equal", "ease", "gather")
BINS = ("target", "other")


def count_fixed(refs, targets, p, q):
    out = {k: {t: [0, 0, 0, 0] for t in KINDS} for k in BINS}
    for op in refs:
        idx = "target" if pair(*op[1:3]) in targets else "other"
        a = residual(p, op) <= 3
        b = residual(q, op) <= 3
        for k in ("all", op[0]):
            z = out[idx][k]
            z[0] += 1
            z[1] += int(a)
            z[2] += int(b and not a)
            z[3] += int(a and not b)
    return out


def compare(key, base, rec, target, context):
    shared = {"active": 0, "eligible": 0, "targets": 0, "gathers": 0}
    if base["generation_rejected"]:
        check(rec == {"rejected": True})
        z = {
            **{k: base[k] for k in FIELDS},
            **dict.fromkeys(EXTRA, 0),
            "by": count_fixed([], set(), None, None),
        }
        return {**shared, "scores": dict.fromkeys(pred.ARMS, z)}
    raw, mapping, links, entry = context
    check(not base["relation_rejected"] and not base["solver_failed"])
    s = original(entry, None, key.split("_")[1])
    ops = s["operations"]
    p = impose(raw, s["vertices"])
    refs = matched_ops(mapping)
    check(
        len(refs) == base["matched"]
        and base["over"] == sum(residual(p, x) > 3 for x in refs)
    )
    ids = solver.targets(p, ops)
    focus = {pair(*ops[j][1:3]) for j in ids}
    remaining = solver.outside(ops, ids)
    shared.update(
        active=int(bool(ids)),
        eligible=int(bool(ids) and base["full_rule"] and not base["joint"]),
        targets=len(ids),
        gathers=sum(x[0] == "gather" for x in ops),
    )
    scores = {}
    memo = {}
    for arm in pred.ARMS:
        update = rec.get(arm, {})
        failed = update.get("state") == "failed"
        if failed:
            # No change is accepted on numerical failure. Keep Base only as the fixed seam fallback.
            z = dict.fromkeys(FIELDS, 0)
            z.update(
                solver_failed=1,
                complete=base["complete"],
                matched=len(refs),
                full_rule=base["full_rule"],
            )
            q = p
        elif "vertices" not in update:
            if arm != "base":
                check(
                    update["state"] in ("idle", "stationary", "reverted")
                    and (update["state"] == "idle") == (not ids)
                )
            z = {k: base[k] for k in FIELDS}
            q = p
        else:
            check(ids and update["state"].startswith("step_"))
            q = impose(raw, update["vertices"])
            check(abs(displacement(raw, q) - update["motion"]) < 1e-7)
            tag = compact(update["vertices"])
            if tag not in memo:
                v, proof = grade(raw, mapping, links, target, s, base, {**s, **update})
                diff = changes(links, proof["post"]["correspondence"])
                v.update(
                    over=proof["over"],
                    lost=diff["lost"],
                    reassigned=diff["reassigned"],
                    strict=v["t2"] * v["complete"],
                    own_bad=sum(residual(q, op) > 3 for op in ops),
                )
                memo[tag] = {k: v[k] for k in FIELDS}
            z = memo[tag].copy()
            check(not any(residual(p, x) <= 3 < residual(q, x) for x in ops))
            check(
                sum(max(0, residual(q, ops[j]) - 3) for j in ids)
                < sum(residual(p, ops[j]) - 3 for j in ids)
            )
        delta = solver.changes(p, q, remaining)
        by = count_fixed(refs, focus, p, q)
        gather_bad = len(solver.targets(q, ops))
        fixed = sum(by[k]["all"][2] for k in BINS)
        broken = sum(by[k]["all"][3] for k in BINS)
        check(arm != "protected" or max(delta, default=0) <= 0.5)
        check(
            failed
            or (
                z["over"] == base["over"] - fixed + broken
                and z["own_bad"] <= base["own_bad"]
            )
        )
        z.update(
            changed=int(q is not p),
            peak_um=round(1000 * displacement(raw, q)),
            outside=len(delta),
            drift=sum(d > 0.5 for d in delta),
            command_gains=len(ids) - gather_bad,
            gather_bad=gather_bad,
            broken=broken,
            fixed=fixed,
            by=by,
        )
        scores[arm] = z
    return {**shared, "scores": scores}


def assess(i, items, sig, src):
    draws, top = items
    get, _, cases, text, refs = src
    d, g, h = get(i)
    ref = refs[i - 1]
    check(
        h["draw8"] == draws["source_row"]
        and all(
            cases[i - 1][k] == ref[k] for k in ("images", "garment_id", "design_id")
        )
    )
    truth = reference(ref)
    contexts = {}
    result = {}
    for key in pred.POLICIES:
        arm = key.split("_")[0]
        base = g["results"][key]
        entry = d["drawings"][arm]
        check(bool(base["generation_rejected"]) == ("invalid" in entry))
        if arm not in contexts and "invalid" not in entry:
            raw = parse_output(text[arm][i - 1], arm)[0]
            mapping, info = intent_transfer(raw, *truth)
            links = info["per_stitch"]
            check(
                not info["n_declared"]
                and compact(links) == compact(g["proof"][arm]["initial"])
            )
            contexts[arm] = raw, mapping, links, entry
        result[key] = compare(
            key, base, draws["policies"][key], truth, contexts.get(arm)
        )
    return {"policies": result, **{k: top[k] for k in history.GROUPS if k != "all"}}


def tables(rows):
    totals = {}
    requests = []
    paired = []
    for group, n in history.GROUPS.items():
        part = [r for r in rows if group == "all" or r[group]]
        check(n == len(part))

        def scores(k, a, part=part):
            return [r["policies"][k]["scores"][a] for r in part]

        for k in pred.POLICIES:
            shared = {
                m: sum(r["policies"][k][m] for r in part)
                for m in ("active", "eligible", "targets", "gathers")
            }
            for a in pred.ARMS:
                sub = scores(k, a)
                tag = {"group": group, "policy": k, "arm": a}
                z = {**tag, "n": n, **shared}
                for m in (*FIELDS, *EXTRA):
                    values = [s[m] for s in sub]
                    if m == "peak_um":
                        z[m] = max(values)
                    elif m.endswith("_ppm"):
                        z[m] = round(sum(values) / n)
                        z[m + "_sum"] = sum(values)
                    else:
                        z[m] = sum(values)
                z["other_loss"] = sum(s["by"]["other"]["all"][3] for s in sub)
                totals[group, k, a] = z
                for pool in BINS:
                    for kind in KINDS:
                        size, passed, gain, loss = [
                            sum(v)
                            for v in zip(
                                *(r["by"][pool][kind] for r in sub), strict=True
                            )
                        ]
                        requests.append(
                            {
                                **tag,
                                "pool": pool,
                                "kind": kind,
                                "support": size,
                                "passed": passed,
                                "gain": gain,
                                "loss": loss,
                                "post": passed + gain - loss,
                            }
                        )
            tests = [
                ("protected", k, "open"),
                ("protected", k, "base"),
                ("open", k, "base"),
            ]
            if k == "program_emitted":
                tests.extend(("protected", b, "protected") for b in pred.POLICIES[1:])
            for a, b, c in tests:
                for m in (
                    "t2",
                    "strict",
                    "verified",
                    "joint",
                    "own",
                    "t1_fail",
                    "over",
                    "fixed",
                    "broken",
                    "other_loss",
                    "iou_ppm",
                    "f1_ppm",
                ):

                    def value(s, m=m):
                        return s[m] if m != "other_loss" else s["by"]["other"]["all"][3]

                    diff = [
                        value(x) - value(y)
                        for x, y in zip(scores(k, a), scores(b, c), strict=True)
                    ]
                    paired.append(
                        {
                            "group": group,
                            "policy": k,
                            "arm": a,
                            "control": b,
                            "variant": c,
                            "metric": m,
                            "n": n,
                            "higher": sum(x > 0 for x in diff),
                            "lower": sum(x < 0 for x in diff),
                            "tie": diff.count(0),
                            "net": sum(diff),
                        }
                    )
    k = pred.POLICIES[0]
    p = totals["all", k, "protected"]
    controls = [totals["all", k, a] for a in ("base", "open")]
    gate = {
        "joint": int(all(p["joint"] > z["joint"] for z in controls)),
        "retain": int(all(p[m] >= z[m] for m in ("verified", "t2") for z in controls)),
        "failures": int(
            all(p[m] <= z[m] for m in ("t1_fail", "solver_failed") for z in controls)
        ),
        "fidelity": int(
            all(
                p[m] + 500 * 1000 >= z[m]
                for m in ("iou_ppm_sum", "f1_ppm_sum")
                for z in controls
            )
        ),
    }
    gate["advance"] = int(all(gate.values()))
    gate["protect"] = int(p["other_loss"] < controls[1]["other_loss"])
    gate["lookup"] = int(
        all(
            p["joint"] > totals["all", b, "protected"]["joint"]
            for b in pred.POLICIES[1:]
        )
    )
    return {
        "gather_neighbors.csv": list(totals.values()),
        "gather_neighbor_requests.csv": requests,
        "gather_neighbor_pairs.csv": paired,
        "gather_neighbor_gate.csv": [gate],
    }


def run(root, val, adr, refs, archive, full, published):
    store.old.private(root)
    cfg = read(root / pred.STUDY / "protocol.json")
    hashes, *src = load_sources(val, adr, refs)
    check(
        cfg["draw"] == hashes["draw8"]
        and cfg["spec"] == digest(pred.SPEC)
        and cfg["code"] == digest(Path(pred.__file__))
        and cfg["modules"][0] == digest(Path(solver.__file__))
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "archives": {
            pred.STUDY: archive,
            history.level.STUDY: history.ARCS[history.level.STUDY],
        },
        "refs": digest(refs),
        "sources": hashes,
        "modules": [digest(Path(m.__file__)) for m in (pred, solver, history, store)],
        "helpers": signature(
            (
                "grade_generated_ease",
                "refine_generated_ease",
                "paired8_transfer",
                "predict_stitch_program",
                "score_stitch_program",
                "rematch_coupled_images",
                "solve_local_seam_graph",
                "score_coupled_images",
                "compare_visible_repairs",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: assess(i, items, sig, src),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))

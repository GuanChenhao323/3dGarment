"""Test particular interval assignments with shared vertices and independent rematching."""

import argparse
import json
from pathlib import Path

from audit_contour_domains import order
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from gather_band_bound import certificate, witness
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from replay_gather_bands import check, restore
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from shared_endpoint_bound import model, worst

from sewable.core.pattern import Stitch
from sewable.eval.metrics import match_edges, match_panels
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

FIELDS = (
    "eligible",
    "joint_excluded",
    "unknown",
    "witness",
    "cut",
    "rematched",
    "directed",
    "clean",
    "added_clean",
    "same_links",
    "same_requests",
)
OPTIONS = ("geometry_map", "fixed", "cycle")


def trial(p, truth, mapping, was_complete):
    gt, graph = truth
    new = p.copy()
    new.stitches = [Stitch(mapping[s.a], mapping[s.b], s.flip) for s in gt.stitches]
    links = {pair(t.a, t.b) for t in new.stitches}
    if len(links) != len(gt.stitches) or len(set(mapping.values())) != len(mapping):
        raise ValueError("Repeated endpoint")
    ops = []
    for key, (kind, a, v, _) in expected(gt, graph).items():
        b = next(y for y in key if y != a)
        op = [kind, mapping[a], mapping[b]]
        if kind != "seam_equal":
            op.append(v)
        ops.append(op)
    metrics = dict.fromkeys(FIELDS, 0)
    metrics["eligible"] = 1
    metrics["same_links"] = int(links == {pair(t.a, t.b) for t in p.stitches})
    problem = model(new, ops)
    proof = certificate(problem)
    metrics["joint_excluded"] = check(problem, proof)
    solution = None if metrics["joint_excluded"] else witness(new, ops)
    if solution:
        q = restore(new, ops, solution)
        metrics["witness"] = 1
        metrics["cut"] = int(not failures(q))
        transfer, _ = intent_transfer(q, *truth)
        post = matched_ops(transfer)
        metrics["rematched"] = int(len(post) == len(ops))
        metrics["directed"] = int(metrics["rematched"] and worst(q, post) <= 3)
        metrics["clean"] = metrics["cut"] * metrics["directed"]
        metrics["added_clean"] = int(metrics["clean"] and not was_complete)

        def canonical(ops):
            return sorted(
                (
                    x[0],
                    pair(*x[1:3]),
                    tuple(x[1]) if x[0] != "seam_equal" else (),
                    *x[3:],
                )
                for x in ops
            )

        metrics["same_requests"] = int(canonical(post) == canonical(ops))
    else:
        metrics["unknown"] = 1 - metrics["joint_excluded"]
    return {"metrics": metrics, "proof": proof, "solution": solution, "operations": ops}


def evaluate(truth, text, arm, case):
    result = {m: {"metrics": dict.fromkeys(FIELDS, 0)} for m in OPTIONS}
    if not case["counts"]["capacity"]:
        return result
    p = parse_output(text, arm)[0]
    gt = truth[0]
    ring = order(p)
    geometrical = {b: a for a, b, _ in match_panels(p, gt)["pairs"]}
    cache = {}
    for m in OPTIONS:
        if m == "geometry_map":
            if not case["counts"]["address_pass"]:
                continue
            inverse = {
                (b, j): (a, i)
                for b, a in geometrical.items()
                for i, j in match_edges(p.panels[a], gt.panels[b]).items()
            }
            mapping = {u: inverse[u] for s in gt.stitches for u in (s.a, s.b)}
        else:
            opt = case["tests"][m]
            if opt["status"] != "assigned":
                continue
            mapping = {tuple(a): (b, ring[b][j]) for a, (b, j) in opt["witness"]}
            if m == "fixed" and any(
                geometrical[a[0]] != b[0] for a, b in mapping.items()
            ):
                raise ValueError("Panel changed")
            for t, indices in order(gt).items():
                seq = [mapping[t, j] for j in indices if (t, j) in mapping]
                if not seq:
                    continue
                u = seq[0][0]
                steps = [
                    (ring[u].index(j) - ring[u].index(seq[0][1])) % len(ring[u])
                    for _, j in seq
                ]
                if steps != sorted(steps) or any(q != u for q, j in seq):
                    raise ValueError("Cyclic order changed")
            if len({a[0] for a in mapping}) != len({a[0] for a in mapping.values()}):
                raise ValueError("Panel collision")
        key = tuple(sorted(mapping.items()))
        if key not in cache:
            cache[key] = trial(p, truth, mapping, case["counts"]["complete"])
        result[m] = cache[key]
    return result


def tables(rows):
    out = []
    for tag in ("all", "seen", "unseen"):
        group = [r for r in rows if tag in ("all", r["support"])]
        if not group:
            continue
        for arm in group[0]["arms"]:
            for m in OPTIONS:
                seq = [r["arms"][arm][m]["metrics"] for r in group]
                out.append(
                    dict(
                        support=tag,
                        arm=arm,
                        method=m,
                        n=len(seq),
                        **{k: sum(r[k] for r in seq) for k in FIELDS},
                    )
                )
    return {"scores.csv": out}


def run(paired, refs, draw, grade, domains, out, pred, first):
    part = "first" if first else "all"
    large = pred is not None
    meta, files = inputs(domains, part, "audit_contour_domains")
    dm, df = inputs(
        draw,
        part if large else "all",
        "close_exhausted_prefix" if large else "draw_role_amount",
    )
    gm, gf = inputs(
        grade,
        part if large else "all",
        "grade_exhausted_prefix" if large else "grade_role_amount",
    )
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and meta["paired"] == digest(paired / "paired.json")
        and meta["large"] == large
        and meta["metrics"] == digest(Path("sewable/eval/metrics.py"))
        and meta["draw"] == digest(draw / "protocol.json")
        and meta["grade"] == digest(grade / "protocol.json")
        and gm["refs"] == digest(refs)
    ):
        raise ValueError("Mismatched study")
    if large:
        root = pred / "first" if first else pred
        seal = read(root / "graded.json")
        cases = read(root / "inputs.json")["cases"]
        if dm["inputs"] != digest(pred / "plan.json") or seal["n"] != (
            8 if first else 500
        ):
            raise ValueError("Changed validation")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_contour_domains",
                    "replay_gather_bands",
                    "shared_endpoint_bound",
                    "gather_band_bound",
                    "score_rule_recovery",
                    "score_coupled_images",
                    "score_stitch_program",
                    "guard_cut_geometry",
                    "draw_port_stream",
                )
            ),
            "source": digest(domains / "protocol.json"),
            "transfer": digest(Path("sewable/eval/sewability.py")),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "replay_contour_domains")[1]
    output = {}
    rows = []
    start = 1 if large else 113
    for i, ref in enumerate(
        cohort(paired, refs)[start - 1 : start + 7 if first else 500], start
    ):
        name = f"case_{i:03d}.json"
        c = checked(domains, files, i)
        if c["input"] != gf[name]:
            raise ValueError("Changed upstream grade")
        if pilot and i < start + 8:
            row = checked(out, pilot, i)
            if row["input"] != files[name]:
                raise ValueError("Changed pilot")
        else:
            truth = reference(ref)
            arms = {}
            for arm, case in c["arms"].items():
                if large:
                    j, k = divmod(i - 1, 8)
                    a = arm.split("_")[0]
                    key = f"batch_{j * 8 + 1:04d}.json"
                    path = root / a / key
                    f = a + "_" + key
                    h = read(draw / f)
                    if not (
                        ref["garment_id"] == cases[i - 1]["garment_id"]
                        and df[f] == digest(draw / f)
                        and h["input"] == digest(path) == seal["batches"][a][j]
                    ):
                        raise ValueError("Changed input")
                    if (
                        arm != a
                        and case == c["arms"][a]
                        and "capacity" not in h["items"][k]
                    ):
                        arms[arm] = arms[a]
                        continue
                    if arm == a:
                        text = read(path)["texts"][k]
                    else:
                        text = h["items"][k]["capacity"]
                        a = "geometry"
                else:
                    g = checked(grade, gf, i)
                    if g["design"] != ref["design_id"] or g["input"] != df[name]:
                        raise ValueError("Wrong image")
                    e = checked(draw, df, i)["entry"]
                    a = "geometry"
                    text = (
                        compact(e["drafts"][e["owners"]["learned"]]["geometry"])
                        if e["status"] == "ok"
                        else ""
                    )
                arms[arm] = evaluate(truth, text, a, case)
            row = {
                "rank": i,
                "source": stamp,
                "input": files[name],
                "support": c["support"],
                "arms": arms,
            }
            record_json(out / name, json.loads(compact(row)))
        rows.append(row)
        output[name] = digest(out / name)
        if i % 25 == 0:
            print(i, flush=True)
    finish(out, part, output, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "domains", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--pred", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))

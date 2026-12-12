"""Compare learned roles on identical generated drawings and a fixed conditional ratio head."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_protected_baselines import FIELDS, combine, paired
from audit_protected_roles import role
from compare_visible_repairs import pair
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from metric_policy_factorial import restrict
from predict_gather_distribution import solve
from predict_stitch_program import digest, read, record_json
from protected_projection import refine
from run_free_boundary import assess, grade, mapping_of
from score_gather_distribution import TYPES, contrast
from score_joint_runs import effect
from score_modal_gather import split
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_protected_projection import plans
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write
from train_gather_distribution import grid, network, provenance
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact, expand

ROLES = (
    "proposed",
    "unmatched",
    "false_gather",
    "correct",
    "reverse",
    "missed",
    "false_equal",
    "false_ease",
)
BASE = ("equal_count", "median_count")


def roles(obj, codes, truth):
    by_key = {pair(*op[1:3]): op for op in expand(obj, restrict(codes))}
    counts = dict.fromkeys(ROLES, 0)
    counts["proposed"] = sum(op[0] == "gather" for op in by_key.values())
    for t in truth:
        tag = role(t, by_key[pair(*t[1:3])])
        if tag == "equal":
            counts["missed"] += int(t[0] == "gather")
        else:
            counts[tag] += 1
            if tag == "false_gather":
                counts["false_ease" if t[0] == "ease" else "false_equal"] += 1
    counts["unmatched"] = counts["proposed"] - sum(
        counts[k] for k in ("correct", "reverse", "false_gather")
    )
    if counts["unmatched"] < 0:
        raise ValueError("Inconsistent coverage")
    return counts


def reuse(old, new):
    def direction(codes):
        return [t[:2] if t else 0 for t in restrict(codes)]

    a, b = direction(old), direction(new)
    if len(a) != len(b):
        raise ValueError("Missing seam")
    if a == b:
        return "median_count"
    if not any(b):
        return "equal_count"
    return "new"


def inputs(pred, rules, trial, probe):
    a = read(pred / "sealed.json")
    b = read(rules / "sealed.json")
    if (
        b["source"] != digest(pred / "sealed.json")
        or b["rules"] != digest(rules / "rules.json")
        or any(a["files"][k] != digest(pred / k) for k in ("draw.json", "paths.json"))
    ):
        raise ValueError("Wrong base")
    ds = read(pred / "draw.json")
    rs = read(rules / "rules.json")
    if probe:
        items = [
            {
                "rank": r["rank"],
                "status": r["status"],
                "teacher": r.get("program"),
                "replay": r.get("opener"),
            }
            for r in rs
        ]
        stamp = digest(rules / "sealed.json")
    else:
        cfg = read(trial / "protocol.json")
        sealed = read(trial / "sealed.json")
        if (
            cfg["small"]
            or cfg["code"]
            != digest(Path(__file__).with_name("train_replay_contexts.py"))
            or read(trial / "done.json")["source"] != digest(trial / "protocol.json")
            or sealed["source"] != digest(trial / "done.json")
            or sealed["control"] != digest(rules / "sealed.json")
            or sealed["rules"] != digest(trial / "rules.json")
        ):
            raise ValueError("Unbound rules")
        items = read(trial / "rules.json")
        stamp = digest(trial / "sealed.json")
    if not len(ds) == len(rs) == len(items) == 500:
        raise ValueError("Lost cases")
    for i, (d, r, t) in enumerate(zip(ds, rs, items, strict=True)):
        if not (
            i + 1 == d["rank"] == r["rank"] == t["rank"]
            and d["status"] == r["status"] == t["status"]
            and r.get("program") == t.get("teacher")
        ):
            raise ValueError("Changed teacher or drawing")
    return ds, items, stamp


def project(
    features, data, serial, plain, pred, rules, trial, density, prior, out, probe, first
):
    net, x, cfg = backbone(features, data, serial, plain, "val")
    ds, items, stamp = inputs(pred, rules, trial, probe)
    paths = read(pred / "paths.json")
    src = read(pred / "sealed.json")
    meta = read(density / "protocol.json")
    done = read(density / "done.json")
    parent = read(prior / "protocol.json")
    if (
        src["fit"] != digest(plain / "done.json")
        or src["paired"] != cfg["paired"]
        or meta["training"] != cfg
        or meta["source"] != src["fit"]
        or meta["helpers"] != provenance()
        or meta["grid"] != grid().tolist()
        or done["source"] != digest(density / "protocol.json")
        or done["weights"] != digest(density / "model.pt")
        or parent["fit"] != digest(density / "done.json")
        or parent["source"] != digest(rules / "sealed.json")
        or parent["grid"] != grid().tolist()
        or parent["code"]
        != digest(Path(__file__).with_name("predict_gather_distribution.py"))
        or read(prior / "done.json")["source"] != digest(prior / "protocol.json")
    ):
        raise ValueError("Different magnitude model")
    head = network()
    head.load_state_dict(
        torch.load(density / "model.pt", map_location="cpu", weights_only=True)
    )
    head.eval()
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "source": stamp,
            "prior": digest(prior / "done.json"),
            "probe": probe,
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "solve_protected_projection",
                    "protected_projection",
                    "free_pair_readout",
                    "score_gather_distribution",
                    "run_free_boundary",
                    "predict_gather_distribution",
                    "score_joint_runs",
                    "audit_protected_baselines",
                    "audit_protected_roles",
                )
            ),
        },
    )
    proof = digest(out / "protocol.json")
    files = {}
    count = 0
    for i in range(8 if first else 500):
        name = f"case_{i + 1:03d}.json"
        d, t = ds[i], items[i]
        if not (out / name).exists():
            row = {"source": proof, "rank": i + 1, "use": "median_count"}
            if d["status"] == "ok":
                row["use"] = reuse(t["teacher"], t["replay"])
                if row["use"] == "new":
                    result = solve(
                        i + 1,
                        net,
                        head,
                        x[i : i + 1],
                        d,
                        paths[i],
                        dict(t, program=t["replay"]),
                    )
                    p = parse_output(compact(d["geometry"]), "geometry")[0]
                    ops, w = plans(
                        d["geometry"], t["replay"], result["choices"], meta["grid"]
                    )
                    row["choices"] = result["choices"]
                    row["anchor"] = result["paths"]["median"]
                    row["better"] = refine(
                        p, ops, row["anchor"], w, meta["grid"], False
                    )
            record_json(out / name, json.loads(compact(row)))
        row = read(out / name)
        if row["source"] != proof or row["rank"] != i + 1:
            raise ValueError("Wrong solution")
        files[name] = digest(out / name)
        count += int(row["use"] == "new")
    record_json(
        out / ("first.json" if first else "done.json"),
        {"source": proof, "files": files},
    )
    print("sealed", len(files), count, flush=True)


def evaluate(d, t, raw, s, proposal, ref):
    row = combine(raw, s, contour_key(*structure(json.loads(ref["geometry_text"]))))
    row["labels"] = s["labels"]
    row["bad"] = {m: s["bad"][m] for m in BASE}
    use = proposal["use"]
    if d["status"] != "ok":
        if not row["raw"]["generation_rejected"] or use != "median_count":
            raise ValueError("Invalid failure")
        row["roles"] = {m: dict.fromkeys(ROLES, 0) for m in ("teacher", "replay")}
    else:
        if use != reuse(t["teacher"], t["replay"]):
            raise ValueError("Different role decision")
        tr = raw["paths"]["trace"]
        truth = tr["oracle"]
        if split(truth) != s["labels"]:
            raise ValueError("Changed match")
        obj = d["geometry"]
        row["roles"] = {m: roles(obj, t[m], truth) for m in ("teacher", "replay")}
    if use in BASE:
        row["replay"] = s[use]
        row["bad"]["replay"] = s["bad"][use]
        return row
    p = parse_output(compact(obj), "geometry")[0]
    ops, _ = plans(obj, t["replay"], proposal["choices"], grid().tolist())
    start = restore(p, **proposal["anchor"]["step"])
    step = proposal["better"]["step"] or proposal["anchor"]["step"]
    v, q = assess(
        p, {"status": "ok", "step": step}, tr, raw["plain"]["raw"], failures(p)
    )
    a, b = [{i for i, op in enumerate(ops) if residual(z, op) > 3} for z in (start, q)]
    if not b <= a or len(a - b) != proposal["better"]["count"]:
        raise ValueError("Incorrect protection")
    final, proof = grade(q, mapping_of(p, ref, tr), tr, v)
    v.update(final)
    v["exact_verified"] = v["verified"] * row["raw"]["exact"]
    row["replay"] = v
    row["checks"] = proof
    row["bad"]["replay"] = [j for j, op in enumerate(truth) if residual(q, op) > 3]
    if v["over"] != len(row["bad"]["replay"]):
        raise ValueError("Count drift")
    return row


def tables(rows):
    summary, totals, contrasts, role_effects = [], [], [], []
    for tag, group in groups(rows):
        for m in ("teacher", "replay"):
            totals.append(
                dict(
                    support=tag,
                    n=len(group),
                    method=m,
                    **{k: sum(r["roles"][m][k] for r in group) for k in ROLES},
                )
            )
        z = np.array(
            [
                [r["roles"]["replay"][k] - r["roles"]["teacher"][k] for k in ROLES]
                for r in group
            ]
        )
        for k, delta, ci in zip(ROLES, z.T, interval(z), strict=True):
            role_effects.append(effect(tag, "replay", "teacher", k, delta, ci))
        for m in (*BASE, "replay"):
            fields = (
                *FIELDS,
                "matched",
                "complete",
                "post_complete",
                "lost",
                "reassigned",
                "t1_fail",
                "fixed",
                "harmed",
            )
            v = {k: sum(r[m][k] for r in group) for k in fields}
            valid = sum(r[m]["valid"] for r in group)
            for k in ("iou_ppm", "f1_ppm"):
                v[k] = round(v[k] / len(group))
            cd = round(sum(r[m]["cd_um"] for r in group) / valid) if valid else ""
            summary.append(
                dict(support=tag, method=m, n=len(group), valid=valid, cd_um=cd, **v)
            )
        for b in BASE:
            contrasts.extend(paired(group, "replay", b, tag))
    return {
        "summary": summary,
        "roles": totals,
        "contrasts": contrasts,
        "role_effects": role_effects,
        "seams": [contrast(rows, k, "replay", b) for k in TYPES for b in BASE],
    }


def score(
    paired_dir,
    refs,
    pred,
    rules,
    trial,
    base,
    archive,
    solved,
    grade0,
    proposal,
    out,
    probe,
    first,
):
    from score_coupled_images import cohort

    ds, items, stamp = inputs(pred, rules, trial, probe)
    marker = proposal / ("first.json" if first else "done.json")
    gate = read(marker)
    cfg = read(proposal / "protocol.json")
    gp = read(grade0 / "protocol.json")
    previous = read(grade0 / "all/done.json")
    control = read(archive / "solve/all/done.json")
    prior = read(solved / "done.json")
    if (
        cfg["source"] != stamp
        or cfg["probe"] != probe
        or cfg["helpers"] != signature(cfg["helpers"])
        or cfg["code"] != digest(Path(__file__))
        or gate["source"] != digest(proposal / "protocol.json")
        or read(pred / "sealed.json")["paired"] != digest(paired_dir / "paired.json")
        or read(solved / "protocol.json")["source"] != cfg["prior"]
        or prior["source"] != digest(solved / "protocol.json")
        or gp["source"] != prior["source"]
        or previous["source"] != digest(grade0 / "protocol.json")
        or gp["archive"] != digest(archive / "solve/all/done.json")
        or control["source"] != digest(archive / "protocol.json")
        or read(archive / "protocol.json")["refs"] != digest(refs)
        or read(archive / "protocol.json")["baseline"] != digest(base / "protocol.json")
        or read(base / "protocol.json")["refs"] != digest(refs)
    ):
        raise ValueError("Unpaired solution")
    cases = cohort(paired_dir, refs)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "source": gate["source"],
            "control": digest(grade0 / "all/done.json"),
            "probe": probe,
        },
    )
    source = digest(out / "protocol.json")
    rows = []
    files = {}
    for i in range(8 if first else 500):
        name = f"case_{i + 1:03d}.json"
        b = archive / "solve" / name
        s = read(grade0 / name)
        sha = digest(proposal / name)
        prop = read(proposal / name)
        if (
            gate["files"][name] != sha
            or prop["source"] != gate["source"]
            or prop["rank"] != i + 1
            or control["files"][name] != digest(b)
            or read(b)["source"][0] != digest(base / name)
            or previous["files"][name] != digest(grade0 / name)
            or s["pred"] != prior["files"][name]
            or s["rank"] != i + 1
        ):
            raise ValueError("Corrupt parent")
        path = out / name
        if not path.exists():
            row = evaluate(ds[i], items[i], read(base / name), s, prop, cases[i])
            row.pop("cluster")
            record_json(path, json.loads(compact(dict(**row, source=source, pred=sha))))
        result = read(path)
        if (
            result["source"] != source
            or result["pred"] != sha
            or result["rank"] != i + 1
        ):
            raise ValueError("Stale score")
        result["cluster"] = contour_key(
            *structure(json.loads(cases[i]["geometry_text"]))
        )
        rows.append(result)
        files[name] = digest(path)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    for name, table in tables(rows).items():
        write(folder / (name + ".csv"), table)
    record_json(
        folder / "done.json",
        {"source": source, "manifest": digest(marker), "files": files},
    )
    print("graded", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True)
    for func, fields in (
        (project, "features data serial plain pred rules trial density prior out"),
        (
            score,
            "paired_dir refs pred rules trial base archive solved grade0 proposal out",
        ),
    ):
        ap = subs.add_parser(func.__name__)
        ap.set_defaults(func=func)
        for key in fields.split():
            ap.add_argument(key, type=Path)
        ap.add_argument("--first", action="store_true")
        ap.add_argument("--probe", action="store_true")
    args = vars(parser.parse_args())
    fn = args.pop("func")
    if args["probe"] and not args["first"]:
        parser.error("Opening-state smoke check uses eight inputs only")
    if not args["out"].resolve().is_relative_to(Path.home().resolve()):
        parser.error("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    fn(**args)

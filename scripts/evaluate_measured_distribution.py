"""Keep generation fixed and switch both gather predictors to measured supervision."""

import argparse
import json
from pathlib import Path

import torch
from audit_boundary_lengths import archive_data
from audit_protected_baselines import combine, paired
from evaluate_replay_contexts import ROLES, roles
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from metric_policy_factorial import restrict
from predict_gather_distribution import solve
from predict_stitch_program import digest, read, record_json
from protected_projection import refine
from run_free_boundary import assess, grade, mapping_of
from score_gather_distribution import TYPES, contrast
from score_modal_gather import split
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_protected_projection import plans
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import write
from train_gather_distribution import grid, network, provenance
from train_measured_distribution import check_budget
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact

ARMS = ("equal_count", "measured", "median_count")
HELPERS = (
    "predict_gather_distribution",
    "protected_projection",
    "solve_protected_projection",
    "train_measured_distribution",
    "evaluate_replay_contexts",
    "run_free_boundary",
    "audit_boundary_lengths",
    "metric_policy_factorial",
    "score_gather_distribution",
    "audit_protected_baselines",
    "free_pair_readout",
)


def policy(d, r):
    if d["rank"] != r["rank"] or d["status"] != r["status"]:
        raise ValueError("Unpaired drawing")
    if d["status"] != "ok":
        return "failed"
    if len(r["measured"]) != len(d["geometry"]["stitches"]):
        raise ValueError("Missing role")
    # Equal role decisions can still give different medians.
    return "solve" if any(restrict(r["measured"])) else "equal_count"


def project(features, data, serial, plain, pred, rules, fit, out, first):
    net, x, cfg = backbone(features, data, serial, plain, "val")
    meta, done = read(fit / "protocol.json"), read(fit / "done.json")
    src, ref = read(pred / "sealed.json"), read(rules / "sealed.json")
    check_budget(done["control"], done["history"])
    if (
        meta["small"]
        or meta["code"]
        != digest(Path(__file__).with_name("train_measured_distribution.py"))
        or meta["helpers"] != provenance()
        or meta["training"] != cfg
        or meta["data"] != digest(data / "protocol.json")
        or meta["grid"] != grid().tolist()
        or meta["source"] != digest(plain / "done.json")
        or done["source"] != digest(fit / "protocol.json")
        or done["weights"] != digest(fit / "model.pt")
        or len(done["history"]) != 18
        or src["fit"] != meta["source"]
        or src["paired"] != cfg["paired"]
        or ref["source"] != digest(pred / "sealed.json")
        or ref["rules"] != digest(rules / "rules.json")
        or any(src["files"][k] != digest(pred / k) for k in ("draw.json", "paths.json"))
    ):
        raise ValueError("Unsealed generator, head or prediction")
    head = network()
    head.load_state_dict(
        torch.load(fit / "model.pt", map_location="cpu", weights_only=True)
    )
    head.eval()
    ds, paths, rs = (
        read(pred / "draw.json"),
        read(pred / "paths.json"),
        read(rules / "rules.json"),
    )
    if not len(x) == len(ds) == len(paths) == len(rs) == 500:
        raise ValueError("Missing inputs")
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(HELPERS),
            "rules": digest(rules / "sealed.json"),
            "fit": digest(fit / "done.json"),
            "control": meta["control"],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(8 if first else 500):
        name = f"case_{i + 1:03d}.json"
        d, r = ds[i], rs[i]
        use = policy(d, r)
        if d["rank"] != i + 1:
            raise ValueError("Changed order")
        if not (out / name).exists():
            row = {"source": stamp, "rank": i + 1, "use": use}
            if use == "solve":
                result = solve(
                    i + 1,
                    net,
                    head,
                    x[i : i + 1],
                    d,
                    paths[i],
                    dict(r, program=r["measured"]),
                )
                p = parse_output(compact(d["geometry"]), "geometry")[0]
                ops, w = plans(
                    d["geometry"], r["measured"], result["choices"], meta["grid"]
                )
                row["choices"] = result["choices"]
                row["anchor"] = result["paths"]["median"]
                row["better"] = refine(p, ops, row["anchor"], w, meta["grid"], False)
            record_json(out / name, json.loads(compact(row)))
        row = read(out / name)
        if row["rank"] != i + 1 or row["source"] != stamp or row["use"] != use:
            raise ValueError("Stale case")
        files[name] = digest(out / name)
        if (i + 1) % 25 == 0:
            print(i + 1, flush=True)
    record_json(
        out / ("first.json" if first else "done.json"),
        {"source": stamp, "files": files},
    )
    print("sealed", len(files), flush=True)


def evaluate(d, r, raw, s, prop, case):
    if (
        policy(d, r) != prop["use"]
        or d["rank"] != prop["rank"]
        or s["rank"] != d["rank"]
    ):
        raise ValueError("Policy mismatch")
    row = combine(raw, s, None)
    row["bad"] = {k: s["bad"][k] for k in ("equal_count", "median_count")}
    row["labels"] = s["labels"]
    row["roles"] = {k: dict.fromkeys(ROLES, 0) for k in ("program", "measured")}
    if bool(row["raw"]["generation_rejected"]) != (prop["use"] == "failed"):
        raise ValueError("Unrecorded failure")
    if prop["use"] != "failed":
        obj = d["geometry"]
        tr = raw["paths"]["trace"]
        truth = tr["oracle"]
        if split(truth) != s["labels"]:
            raise ValueError("Wrong declarations")
        row["roles"] = {k: roles(obj, r[k], truth) for k in row["roles"]}
    if prop["use"] != "solve":
        row["measured"] = row["equal_count"]
        row["bad"]["measured"] = row["bad"]["equal_count"]
        return row
    p = parse_output(compact(obj), "geometry")[0]
    ops, _ = plans(obj, r["measured"], prop["choices"], grid().tolist())
    start = restore(p, **prop["anchor"]["step"])
    step = prop["better"]["step"] or prop["anchor"]["step"]
    v, q = assess(
        p, {"status": "ok", "step": step}, tr, raw["plain"]["raw"], failures(p)
    )
    a, b = [{i for i, op in enumerate(ops) if residual(z, op) > 3} for z in (start, q)]
    if not b <= a or len(a - b) != prop["better"]["count"]:
        raise ValueError("Incorrect protection")
    final, proof = grade(q, mapping_of(p, case, tr), tr, v)
    v.update(final)
    v["exact_verified"] = v["verified"] * row["raw"]["exact"]
    row["measured"] = v
    row["checks"] = proof
    row["bad"]["measured"] = [j for j, op in enumerate(truth) if residual(q, op) > 3]
    if len(row["bad"]["measured"]) != v["over"]:
        raise ValueError("Score drift")
    return row


def tables(rows):
    summary, counts, contrasts, seams = [], [], [], []
    for tag, g in groups(rows):
        for m in ARMS:
            v = {
                k: sum(r[m][k] for r in g)
                for k in (
                    "valid",
                    "matched",
                    "complete",
                    "over",
                    "fixed",
                    "harmed",
                    "t1_fail",
                    "t2",
                    "strict",
                    "verified",
                    "exact_verified",
                    "post_complete",
                    "lost",
                    "reassigned",
                )
            }
            for k in ("iou_ppm", "f1_ppm"):
                v[k] = round(sum(r[m][k] for r in g) / len(g))
            v["cd_um"] = (
                round(sum(r[m]["cd_um"] for r in g) / v["valid"]) if v["valid"] else ""
            )
            summary.append(dict(support=tag, method=m, n=len(g), **v))
        for m in ("program", "measured"):
            counts.append(
                dict(
                    support=tag,
                    method=m,
                    n=len(g),
                    **{k: sum(r["roles"][m][k] for r in g) for k in ROLES},
                )
            )
        for a, b in (
            ("median_count", "measured"),
            ("measured", "equal_count"),
            ("median_count", "equal_count"),
        ):
            contrasts.extend(paired(g, a, b, tag))
            seams.extend(dict(support=tag, **contrast(g, k, a, b)) for k in TYPES)
    return {"summary": summary, "roles": counts, "contrasts": contrasts, "seams": seams}


def score(
    paired_dir,
    refs,
    pred,
    rules,
    base,
    archive,
    draw,
    solutions,
    grade0,
    proposal,
    out,
    first,
):
    from score_coupled_images import cohort

    get = archive_data(pred, rules, base, archive, draw, solutions, grade0)
    cfg = read(proposal / "protocol.json")
    marker = proposal / ("first.json" if first else "done.json")
    lock = read(marker)
    if (
        cfg["rules"] != digest(rules / "sealed.json")
        or cfg["helpers"] != signature(HELPERS)
        or cfg["code"] != digest(Path(__file__))
        or lock["source"] != digest(proposal / "protocol.json")
        or cfg["control"] != read(draw / "protocol.json")["fit"]
        or read(pred / "sealed.json")["paired"] != digest(paired_dir / "paired.json")
        or read(archive / "protocol.json")["refs"] != digest(refs)
        or read(base / "protocol.json")["refs"] != digest(refs)
    ):
        raise ValueError("Wrong comparison")
    cases = cohort(paired_dir, refs)
    ds, rs = read(pred / "draw.json"), read(rules / "rules.json")
    record_json(
        out / "protocol.json",
        {"source": lock["source"], "control": digest(grade0 / "all/done.json")},
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(8 if first else 500):
        name = f"case_{i + 1:03d}.json"
        sha = digest(proposal / name)
        prop = read(proposal / name)
        if sha != lock["files"][name] or prop["source"] != lock["source"]:
            raise ValueError("Changed solution")
        s, _, _ = get(i + 1)
        if not (out / name).exists():
            row = evaluate(ds[i], rs[i], read(base / name), s, prop, cases[i])
            record_json(
                out / name, json.loads(compact(dict(**row, source=stamp, pred=sha)))
            )
        row = read(out / name)
        if row["source"] != stamp or row["pred"] != sha or row["rank"] != i + 1:
            raise ValueError("Stale grade")
        row["cluster"] = contour_key(*structure(json.loads(cases[i]["geometry_text"])))
        rows.append(row)
        files[name] = digest(out / name)
        if (i + 1) % 25 == 0:
            print(i + 1, flush=True)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    for key, t in tables(rows).items():
        write(folder / (key + ".csv"), t)
    record_json(
        folder / "done.json",
        {"source": stamp, "files": files, "manifest": digest(marker)},
    )
    print("graded", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(required=True)
    for fn, keys in (
        (project, "features data serial plain pred rules fit out"),
        (
            score,
            "paired_dir refs pred rules base archive draw solutions grade0 proposal out",
        ),
    ):
        cmd = sub.add_parser(fn.__name__)
        cmd.set_defaults(func=fn)
        for key in keys.split():
            cmd.add_argument(key, type=Path)
        cmd.add_argument("--first", action="store_true")
    args = vars(ap.parse_args())
    action = args.pop("func")
    if not args["out"].resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    args["out"].mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    action(**args)

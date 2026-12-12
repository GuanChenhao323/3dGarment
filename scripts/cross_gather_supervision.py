"""Cross the training sources of gather roles and amounts without changing the drawing."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from audit_protected_baselines import paired
from evaluate_measured_distribution import HELPERS, evaluate
from metric_policy_factorial import restrict
from predict_gather_distribution import solve
from predict_stitch_program import digest, read, record_json
from protected_projection import refine
from score_gather_distribution import TYPES, contrast
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_protected_projection import plans
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import write
from train_gather_distribution import grid, network, provenance
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact

# Names give the source of the role first, followed by the source of the amount.
CROSS = {
    "program_measured": ("program", "measured"),
    "measured_program": ("measured", "program"),
}
DIAG = {"program": "median_count", "measured": "measured"}
ALL = ("median_count", "program_measured", "measured_program", "measured")
PAIRS = (
    ("median_count", "program_measured"),
    ("measured_program", "measured"),
    ("median_count", "measured_program"),
    ("program_measured", "measured"),
)
DEPS = (*HELPERS, "evaluate_measured_distribution", "train_gather_distribution")


def route(d, r, role, amount):
    if (
        role == amount
        or {role, amount} != set(DIAG)
        or d["rank"] != r["rank"]
        or d["status"] != r["status"]
    ):
        raise ValueError("Invalid pairing")
    if d["status"] != "ok":
        return "equal_count"

    def key(m):
        out = [x[:2] if x else 0 for x in restrict(r[m])]
        if len(out) != len(d["geometry"]["stitches"]):
            raise ValueError("Wrong addresses")
        return out

    a, b = key(role), key(amount)
    if not any(a):
        return "equal_count"
    return DIAG[amount] if a == b else "solve"


def project(features, data, serial, plain, pred, rules, original, measured, out, first):
    net, x, cfg = backbone(features, data, serial, plain, "val")
    src = read(pred / "sealed.json")
    key = read(rules / "sealed.json")
    if (
        src["fit"] != digest(plain / "done.json")
        or src["paired"] != cfg["paired"]
        or key["source"] != digest(pred / "sealed.json")
        or key["rules"] != digest(rules / "rules.json")
        or any(src["files"][k] != digest(pred / k) for k in ("paths.json", "draw.json"))
    ):
        raise ValueError("Unbound predictions")
    heads = {}
    for m, folder in (("program", original), ("measured", measured)):
        meta, done = read(folder / "protocol.json"), read(folder / "done.json")
        if (
            done["source"] != digest(folder / "protocol.json")
            or meta["training"] != cfg
            or meta["source"] != src["fit"]
            or meta["helpers"] != provenance()
            or meta["grid"] != grid().tolist()
            or done["weights"] != digest(folder / "model.pt")
            or len(done["history"]) != 18
        ):
            raise ValueError("Wrong fit")
        if m == "measured" and (
            meta["control"] != digest(original / "done.json")
            or meta["small"]
            or meta["code"] != signature(DEPS)["train_measured_distribution"]
        ):
            raise ValueError("Wrong treatment")
        model = network()
        model.load_state_dict(
            torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        )
        heads[m] = model.eval()
    ds, paths, rs = (
        read(pred / "draw.json"),
        read(pred / "paths.json"),
        read(rules / "rules.json"),
    )
    if not len(ds) == len(x) == len(rs) == len(paths) == 500:
        raise ValueError("Missing case")
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(DEPS),
            "rules": digest(rules / "sealed.json"),
            "fit": digest(measured / "done.json"),
            "control": digest(original / "done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    counts = Counter()
    for i in range(8 if first else 500):
        name = f"case_{i + 1:03d}.json"
        d, r = ds[i], rs[i]
        if d["rank"] != i + 1:
            raise ValueError("Order changed")
        if not (out / name).exists():
            row = {"rank": i + 1, "source": stamp}
            for m, (role, amount) in CROSS.items():
                use = route(d, r, role, amount)
                item = {"use": use, "rank": i + 1}
                if use == "solve":
                    v = solve(
                        i + 1,
                        net,
                        heads[amount],
                        x[i : i + 1],
                        d,
                        paths[i],
                        dict(r, program=r[role]),
                    )
                    p = parse_output(compact(d["geometry"]), "geometry")[0]
                    ops, w = plans(d["geometry"], r[role], v["choices"], meta["grid"])
                    anchor = v["paths"]["median"]
                    item.update(
                        choices=v["choices"],
                        anchor=anchor,
                        better=refine(p, ops, anchor, w, meta["grid"], False),
                    )
                row[m] = item
            record_json(out / name, json.loads(compact(row)))
        row = read(out / name)
        if row["source"] != stamp or row["rank"] != i + 1:
            raise ValueError("Cache mismatch")
        for m, pair in CROSS.items():
            if row[m]["use"] != route(d, r, *pair):
                raise ValueError("Wrong branch")
            counts[m] += int(row[m]["use"] == "solve")
        files[name] = digest(out / name)
        if (i + 1) % 50 == 0:
            print(i + 1, dict(counts), flush=True)
    record_json(
        out / ("first.json" if first else "done.json"),
        {"source": stamp, "files": files, "counts": dict(counts)},
    )
    print("sealed", len(files), dict(counts), flush=True)


def tables(rows):
    summary, tests, seams = [], [], []
    for tag, g in groups(rows):
        for m in ALL:
            stats = {
                k: sum(r[m][k] for r in g)
                for k in (
                    "valid",
                    "matched",
                    "over",
                    "fixed",
                    "harmed",
                    "t1_fail",
                    "t2",
                    "verified",
                    "exact_verified",
                    "complete",
                    "lost",
                    "reassigned",
                )
            }
            for k in ("iou_ppm", "f1_ppm"):
                stats[k] = round(sum(r[m][k] for r in g) / len(g))
            stats["cd_um"] = (
                round(sum(r[m]["cd_um"] for r in g) / stats["valid"])
                if stats["valid"]
                else ""
            )
            summary.append(dict(support=tag, method=m, n=len(g), **stats))
        for a, b in PAIRS:
            tests.extend(paired(g, a, b, tag))
            seams.extend(dict(support=tag, **contrast(g, k, a, b)) for k in TYPES)
    return {"summary": summary, "contrasts": tests, "seams": seams}


def score(
    paired_dir,
    refs,
    pred,
    rules,
    base,
    archive,
    grade0,
    diag,
    baseline,
    cross,
    out,
    first,
):
    from score_coupled_images import cohort

    part = "first" if first else "all"
    fname = "first.json" if first else "done.json"
    old = read(baseline / part / "done.json")
    orig = read(grade0 / "all/done.json")
    ref = read(archive / "solve/all/done.json")
    status = read(baseline / "protocol.json")
    lock = read(cross / fname)
    cfg = read(cross / "protocol.json")
    params = read(diag / "protocol.json")
    src = read(pred / "sealed.json")
    key = read(rules / "sealed.json")
    if (
        cfg["helpers"] != signature(DEPS)
        or cfg["code"] != digest(Path(__file__))
        or lock["source"] != digest(cross / "protocol.json")
        or any(cfg[k] != params[k] for k in ("rules", "fit", "control"))
        or params["code"] != cfg["helpers"]["evaluate_measured_distribution"]
        or old["source"] != digest(baseline / "protocol.json")
        or old["manifest"] != digest(diag / fname)
        or status["source"] != digest(diag / "protocol.json")
        or status["control"] != digest(grade0 / "all/done.json")
        or read(grade0 / "protocol.json")["archive"]
        != digest(archive / "solve/all/done.json")
        or orig["source"] != digest(grade0 / "protocol.json")
        or cfg["rules"] != digest(rules / "sealed.json")
        or key["rules"] != digest(rules / "rules.json")
        or key["source"] != digest(pred / "sealed.json")
        or src["files"]["draw.json"] != digest(pred / "draw.json")
        or src["paired"] != digest(paired_dir / "paired.json")
        or ref["source"] != digest(archive / "protocol.json")
        or read(archive / "protocol.json")["refs"] != digest(refs)
        or read(archive / "protocol.json")["baseline"] != digest(base / "protocol.json")
    ):
        raise ValueError("Unpaired diagonal results")
    cases = cohort(paired_dir, refs)
    ds, rs = read(pred / "draw.json"), read(rules / "rules.json")
    record_json(
        out / "protocol.json", {"source": lock["source"], "prior": old["source"]}
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(8 if first else 500):
        name = f"case_{i + 1:03d}.json"
        d, r = ds[i], rs[i]
        s, prop = read(baseline / name), read(cross / name)
        if (
            old["files"][name] != digest(baseline / name)
            or lock["files"][name] != digest(cross / name)
            or ref["files"][name] != digest(archive / "solve" / name)
            or read(archive / "solve" / name)["source"][0] != digest(base / name)
            or orig["files"][name] != digest(grade0 / name)
            or not i + 1 == s["rank"] == prop["rank"] == d["rank"]
            or prop["source"] != lock["source"]
            or s["source"] != old["source"]
        ):
            raise ValueError("Changed case")
        if not (out / name).exists():
            row = {
                "rank": i + 1,
                "source": stamp,
                "prior": old["files"][name],
                "pred": lock["files"][name],
                "bad": {},
                "checks": {},
            }
            for m, (role, amount) in CROSS.items():
                use = route(d, r, role, amount)
                if prop[m]["use"] != use:
                    raise ValueError("Route changed")
                v = s
                if use == "solve":
                    v = evaluate(
                        d,
                        dict(r, measured=r[role]),
                        read(base / name),
                        read(grade0 / name),
                        prop[m],
                        cases[i],
                    )
                    if (
                        v["labels"] != s["labels"]
                        or v["roles"]["measured"] != s["roles"][role]
                    ):
                        raise ValueError("Changed independent labels or role decisions")
                    row["checks"][m] = v["checks"]
                    use = "measured"
                row[m] = v[use]
                row["bad"][m] = v["bad"][use]
            record_json(out / name, json.loads(compact(row)))
        row = read(out / name)
        if (
            row["source"] != stamp
            or row["prior"] != old["files"][name]
            or row["pred"] != lock["files"][name]
            or row["rank"] != i + 1
        ):
            raise ValueError("Stale result")
        for m in CROSS:
            s[m] = row[m]
            s["bad"][m] = row["bad"][m]
        s["cluster"] = contour_key(*structure(json.loads(cases[i]["geometry_text"])))
        rows.append(s)
        files[name] = digest(out / name)
        if (i + 1) % 50 == 0:
            print(i + 1, flush=True)
    folder = out / part
    folder.mkdir(exist_ok=True)
    for k, t in tables(rows).items():
        write(folder / (k + ".csv"), t)
    record_json(
        folder / "done.json",
        {
            "source": stamp,
            "files": files,
            "prior": digest(baseline / part / "done.json"),
            "manifest": digest(cross / fname),
        },
    )
    print("graded", len(files), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(required=True)
    for fn, keys in (
        (project, "features data serial plain pred rules original measured out"),
        (
            score,
            "paired_dir refs pred rules base archive grade0 diag baseline cross out",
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

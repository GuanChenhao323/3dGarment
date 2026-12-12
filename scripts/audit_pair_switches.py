"""Post-hoc interventions on changed stable outcomes. Never used for inference."""

import argparse
from collections import Counter
from pathlib import Path

from compare_visible_repairs import pair
from diagnose_shared_lengths import REASONS, explain, mismatch
from free_pair_readout import predictions
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from run_free_boundary import grade, mapping_of
from score_stitch_program import parse_output
from seam_fragments import signature
from shared_lengths import materialize
from solve_local_seam_graph import residual
from solve_shared_lengths import attempt
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact

CHANGES = ("wrong_kind", "wrong_side", "amount")
POLICIES = (*CHANGES, "all_errors", "no_ease")


def replace(ops, truth, policy):
    if policy not in POLICIES:
        raise ValueError("Unknown correction")
    refs = {pair(*t[1:3]): t for t in truth}
    if len(refs) != len(ops) or set(refs) != {pair(*t[1:3]) for t in ops}:
        raise ValueError("Interventions require complete pairs")
    result = []
    for t in ops:
        ref = refs[pair(*t[1:3])]
        if policy == "no_ease" and t[0] == "ease":
            result.append(["seam_equal", *pair(*t[1:3])])
        elif policy == "all_errors" or mismatch(ref, t) == policy:
            result.append(ref)
        else:
            result.append(t)
    return result


def verify(q, tr, ctx):
    bad = [j for j, t in enumerate(tr["oracle"]) if residual(q, t) > 3]
    issue = int(bool(failures(q)))
    stats = {
        "matched": len(tr["oracle"]),
        "complete": 1,
        "cut_directed": int(not bad and not issue),
        "t1_fail": issue,
    }
    metrics, _ = grade(q, ctx, tr, stats)
    return {
        "verified": metrics["verified"],
        "violations": bad,
        "stable": metrics["stable_cut"],
        "t2": metrics["t2"],
        "t1_fail": issue,
    }


def inspect(d, extra, base, archive, ref):
    if (
        not d["rank"] == extra["rank"] == base["rank"] == archive["rank"]
        or not base["plain"]["raw"]["complete"]
    ):
        raise ValueError("Changed or incomplete example")
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    ops = predictions(d["geometry"], extra, p)["program"]
    tr = base["paths"]["trace"]
    ctx = mapping_of(p, ref, tr)
    truth = tr["oracle"]
    checks = {}
    for m in ("program", "equal", "declared"):
        q = materialize(p, **archive["paths"][m]["step"])
        checks[m] = verify(q, tr, ctx)
        if (
            checks[m]["verified"] != archive[m]["verified"]
            or len(checks[m]["violations"]) != archive[m]["over"]
        ):
            raise ValueError("Changed grade")
    by = {pair(*t[1:3]): t for t in ops}
    edits = Counter(mismatch(t, by[pair(*t[1:3])]) for t in truth)
    q = materialize(p, **archive["paths"]["program"]["step"])
    reasons = []
    for j in checks["program"]["violations"]:
        t = truth[j]
        u, v = [q.edge(tuple(k)).length() for k in t[1:3]]
        reasons.append(explain(t, by[pair(*t[1:3])], u, v))
    cache = {compact(ops): checks["program"], compact(truth): checks["declared"]}
    for policy in POLICIES:
        new = replace(ops, truth, policy)
        key = compact(new)
        if key not in cache:
            ev = attempt(p, new)
            if ev["status"] != "ok":
                raise ValueError("Counterfactual solve failed")
            cache[key] = verify(materialize(p, **ev["step"]), tr, ctx)
        checks[policy] = cache[key]
    if checks["declared"] != checks["all_errors"]:
        raise ValueError("Changed reference projection")
    kinds = {t[0] for t in truth}
    return {
        "change": "gained" if checks["program"]["verified"] else "lost",
        "stratum": (
            "gather" if "gather" in kinds else ("ease" if "ease" in kinds else "plain")
        ),
        "edits": dict(edits),
        "reasons": reasons,
        "checks": checks,
    }


def summary(items):
    rows = []
    for change in ("gained", "lost"):
        for group in ("total", "plain", "ease", "gather"):
            subset = [
                x
                for x in items
                if x["change"] == change and group in ("total", x["stratum"])
            ]
            row = {"change": change, "stratum": group, "n": len(subset)}
            for k in CHANGES:
                row["any_" + k] = sum(x["edits"].get(k, 0) > 0 for x in subset)
            for k in REASONS:
                row["bad_" + k] = sum(x["reasons"].count(k) for x in subset)
            row["no_bad"] = sum(not x["reasons"] for x in subset)
            for m in POLICIES:
                row["verified_" + m] = sum(x["checks"][m]["verified"] for x in subset)
            rows.append(row)
    return rows


def run(paired, refs, serial, original, pred, baseline, extra, archive, out):
    from score_serial_plain import sources

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases, _, pairs, unseen = sources(paired, refs, serial, original, pred)
    cfg = read(archive / "protocol.json")
    seal = read(archive / "solve/all/done.json")
    new = read(extra / "rules.json")
    if (
        len(cases) != 500
        or len(new) != 500
        or cfg["prediction"] != digest(extra / "sealed.json")
        or read(extra / "sealed.json")["rules"] != digest(extra / "rules.json")
        or cfg["code"] != digest(Path(__file__).with_name("score_pair_readout.py"))
        or cfg["helpers"] != signature(cfg["helpers"])
        or seal["source"] != digest(archive / "protocol.json")
        or read(baseline / "protocol.json")["source"] != digest(pred / "done.json")
    ):
        raise ValueError("Wrong study")
    out.mkdir(parents=True, exist_ok=True)
    results = []
    totals = Counter()
    for i, (d, _) in enumerate(pairs, 1):
        name = f"case_{i:03d}.json"
        path = archive / "solve" / name
        a = read(path)
        if (
            a["rank"] != i
            or a["unseen"] != unseen[i - 1]
            or digest(path) != seal["files"][name]
        ):
            raise ValueError("Modified archive")
        for m in ("program", "equal"):
            totals[m] += a[m]["verified"]
        if a["program"]["verified"] == a["equal"]["verified"]:
            continue
        b = read(baseline / name)
        if b["source"] != digest(original / name):
            raise ValueError("Invalid trace")
        x = inspect(d, new[i - 1], b, a, cases[i - 1])
        record_json(
            out / name,
            dict(rank=i, archive=digest(path), source=digest(baseline / name), **x),
        )
        results.append(x)
    rows = summary(results)
    if rows[0]["n"] - rows[4]["n"] != totals["program"] - totals["equal"]:
        raise ValueError("Changed denominator")
    record_json(
        out / "protocol.json",
        {
            "n": len(cases),
            "counts": dict(totals),
            "code": digest(Path(__file__)),
            "seal": digest(archive / "solve/all/done.json"),
            "helpers": signature(
                (
                    "diagnose_shared_lengths",
                    "free_pair_readout",
                    "shared_lengths",
                    "solve_shared_lengths",
                    "run_free_boundary",
                )
            ),
        },
    )
    write(out / "summary.csv", rows)
    print("complete", len(cases), len(results), len(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "serial",
        "original",
        "pred",
        "baseline",
        "extra",
        "archive",
        "out",
    ):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))

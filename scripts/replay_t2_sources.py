"""Replay two sources of T2 intent at fixed final vertices and fixed correspondences."""

import argparse
import math
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import restore
from score_stitch_program import checked, parse_output
from summarize_visual_mates import interval, write

from sewable.core import Constraint, ConstraintGraph
from sewable.eval.sewability import schema_rejection, t2_from_report
from sewable.eval.stats import mcnemar
from sewable.gen.stitch_program import compact

OPTIONS = {
    "base_raw": ("base", "raw"),
    "base_equal": ("base", "equal"),
    "program_raw": ("program", "raw"),
    "program_equal": ("program", "equal"),
    "program_solved": ("program", "visual_program"),
}
ENDPOINTS = ("native", "transferred", "independent", "strict", "verified")
FIELDS = (
    "valid",
    *ENDPOINTS,
    "native_only",
    "transfer_only",
    "gate_loss",
    "partial",
    "missing_reference",
    "extra_stitch",
    "cut_failure",
    "unstable_or_directed",
    "original_directed_loss",
    "rematch_loss",
    "native_warn",
    "reference_warn",
    "changed_checks",
    "changed_on_matched",
    "native_only_matched",
    "transfer_only_matched",
)


def verify(p, ops):
    """Check every predicted stitch with the stated operation, plain where unspecified."""
    graph = ConstraintGraph()
    keys = {pair(s.a, s.b) for s in p.stitches}
    ref = {pair(a, b): [kind, tuple(a), tuple(b), *rest] for kind, a, b, *rest in ops}
    if (
        not keys
        or len(ref) != len(ops)
        or not ref.keys() <= keys
        or len(keys) != len(p.stitches)
    ):
        raise ValueError("Invalid seam references")
    for i, k in enumerate(sorted(keys)):
        kind, a, b, *rest = ref.get(k, ["seam_equal", *k])
        args = {"a": a, "b": b}
        if kind != "seam_equal":
            (value,) = rest
            args[{"ease": "r_max", "gather": "r"}[kind]] = value
        elif rest:
            raise ValueError("Plain with amount")
        graph.add(Constraint(kind, args, "derived", id=f"check:{i}"))
    if schema_rejection(p, graph):
        raise ValueError("Invalid replay graph")
    report, passed, seen = checked(p, graph)
    if seen != keys and report["summary"]["T0"]["status"] != "fail":
        raise ValueError("Skipped stitch")
    return (
        int(seen == keys and t2_from_report(report)),
        passed,
        int(report["summary"]["T1"]["status"] == "fail"),
        int(
            any(
                v["check"] == "ease_orientation" and v["status"] == "warn"
                for v in report["items"]
            )
        ),
    )


def decompose(native, transferred, matched, pred, gt, cut, stable):
    if not 0 <= matched <= min(pred, gt):
        raise ValueError("Bad coverage")
    independent = transferred * int(matched > 0)
    strict = independent * int(matched == pred == gt)
    if stable and (cut or matched != pred or matched != gt):
        raise ValueError("Stable requires complete, cut-safe output")
    verified = strict * stable
    row = {
        "valid": 1,
        "native": native,
        "transferred": transferred,
        "independent": independent,
        "strict": strict,
        "verified": verified,
        "native_only": native * (1 - transferred),
        "transfer_only": transferred * (1 - native),
        "gate_loss": transferred - independent,
        "partial": independent - strict,
        "missing_reference": independent * int(matched < gt),
        "extra_stitch": independent * int(matched < pred),
        "cut_failure": strict * cut,
        "unstable_or_directed": strict * (1 - cut) - verified,
    }
    if (
        native
        - row["native_only"]
        + row["transfer_only"]
        - row["gate_loss"]
        - row["partial"]
        - row["cut_failure"]
        - row["unstable_or_directed"]
        != verified
    ):
        raise ValueError("Accounting")
    return row


def replay(obj, rules, trace, raw, summary, m):
    if not summary["valid"]:
        if summary["t2"] or summary["stable_cut"]:
            raise ValueError("Invalid accepted")
        return dict.fromkeys(FIELDS, 0)
    source = next(r for r in raw if r["method"] == m)
    if source["status"] not in ("ok", "no_match") or source["method"] != m:
        raise ValueError("Invalid status")
    oracle = trace["oracle"]
    q = restore(obj, trace[m], oracle)
    if source["n_pred"] != len(q.stitches) or source["matched"] != len(oracle):
        raise ValueError("Coverage mismatch")
    native_ops = []
    if m == "visual_program":
        _, native_ops, err = parse_output(
            compact({**obj, "relations": rules[m]}), "program"
        )
        if err or len(native_ops) != len(q.stitches):
            raise ValueError("Incomplete native program")
    a, at, cut, own_warning = verify(q, native_ops)
    b, bt, other, ref_warning = verify(q, oracle)
    row = decompose(
        a, b, len(oracle), len(q.stitches), source["n_gt"], cut, summary["stable_cut"]
    )
    if (
        cut != other
        or cut != source["t1_fail"]
        or row["independent"] != summary["t2"]
        or row["independent"] != source["t2"]
        or row["strict"] != source["strict"]
    ):
        raise ValueError("Frozen outcome changed")
    matched = {pair(*op[1:3]) for op in oracle}
    row.update(
        native_warn=a * own_warning,
        reference_warn=row["independent"] * ref_warning,
        original_directed_loss=row["strict"] * (1 - cut) * (1 - source["directed"]),
        rematch_loss=row["strict"] * (1 - cut) * source["directed"] - row["verified"],
        changed_checks=len(at ^ bt),
        changed_on_matched=len((at ^ bt) & matched),
        native_only_matched=len((at - bt) & matched),
        transfer_only_matched=len((bt - at) & matched),
    )
    if (
        row["rematch_loss"] < 0
        or row["original_directed_loss"] + row["rematch_loss"]
        != row["unstable_or_directed"]
    ):
        raise ValueError("Bad decomposition")
    return row


def counts(a, b):
    if len(a) != len(b) or not a or not set(a + b) <= {0, 1}:
        raise ValueError("Incomplete contrast")
    higher = sum(x > y for x, y in zip(a, b, strict=True))
    lower = sum(x < y for x, y in zip(a, b, strict=True))
    both = sum(x * y for x, y in zip(a, b, strict=True))
    n = len(a)
    nd = higher + lower
    exact = min(
        1.0, 2 * sum(math.comb(nd, j) for j in range(min(higher, lower) + 1)) / (2**nd)
    )
    test = mcnemar(a, b)
    if (test["n"], test["n10"], test["n01"]) != (n, higher, lower) or not math.isclose(
        exact, test["p_exact"], rel_tol=1e-9, abs_tol=1e-15
    ):
        raise ValueError("McNemar mismatch")
    return {
        "higher": higher,
        "lower": lower,
        "both": both,
        "neither": n - nd - both,
        "exact_p_ppb": round(exact * 1e9),
    }


def summarize(rows):
    totals = []
    diffs = []
    for s in ("total", "seen", "unseen"):
        group = [r for r in rows if s == "total" or r["unseen"] == int(s == "unseen")]
        n = len(group)
        if not n:
            continue
        for k in OPTIONS:
            totals.append(
                {
                    "support": s,
                    "n": n,
                    "method": k,
                    **{f: sum(r[k][f] for r in group) for f in FIELDS},
                }
            )
        for k in list(OPTIONS)[:-1]:
            a = [[r["program_solved"][m] for r in group] for m in ENDPOINTS]
            b = [[r[k][m] for r in group] for m in ENDPOINTS]
            ci = interval((np.asarray(a) - np.asarray(b)).T)
            for m, x, y, (avg, lo, hi) in zip(ENDPOINTS, a, b, ci, strict=True):
                diffs.append(
                    {
                        "support": s,
                        "n": n,
                        "control": k,
                        "endpoint": m,
                        **counts(x, y),
                        "diff_ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return totals, diffs


def read_inputs(kind, pred, grade, first):
    meta = read(grade / "protocol.json")
    scorer = {
        "joint": "grade_joint_intent",
        "serial": "score_anonymous",
        "slots": "score_slots",
    }[kind]
    if meta["code"] != digest(Path(__file__).with_name(scorer + ".py")) or any(
        digest(Path(__file__).with_name(k + ".py")) != v
        for k, v in meta.get("sources", meta.get("helpers", {})).items()
    ):
        raise ValueError("Scorer changed")
    tables = {}
    if kind == "joint":
        n = 500
        for a in ("geometry", "program"):
            d = pred / a / "reranked"
            if [
                digest(d / s / "protocol.json")
                for s in ("graphs", "draw", "rules", "structure")
            ] != meta["inputs"][a]:
                raise ValueError("Unbound source")
            f = d / "draw/predictions.json"
            g = d / "rules/rules.json"
            if (
                digest(f) != read(f.with_name("protocol.json"))["predictions"]
                or digest(g) != read(g.with_name("protocol.json"))["rules"]
            ):
                raise ValueError("Changed inputs")
            tables[a] = list(zip(read(f), read(g), strict=True))
    else:
        source = read(pred / "protocol.json")
        n = 32 if source["pilot"] else 500
        if kind == "serial":
            if meta["inputs"] != digest(pred / "protocol.json"):
                raise ValueError("Wrong source")
            for a in ("geometry", "program"):
                tables[a] = list(
                    zip(
                        read(pred / a / "legal/draw.json"),
                        read(pred / a / "legal/rules.json"),
                        strict=True,
                    )
                )
        else:
            if meta["input"] != digest(pred / "done.json"):
                raise ValueError("Changed archive")
            source = read(pred / "done.json")
            if source["source"] != digest(pred / "protocol.json"):
                raise ValueError("Unbound slots")
            for a in ("plain", "program"):
                tables[a] = []
                for i in range(1, n + 1):
                    path = f"{a}/case_{i:03d}.json"
                    if path not in source["files"]:
                        raise ValueError("Absent slot")
                    u = read(pred / path)
                    tables[a].append((u["draw"], u["rules"]))
        if any(digest(pred / f) != v for f, v in source["files"].items()):
            raise ValueError("Changed file")
    if any(len(v) != n for v in tables.values()):
        raise ValueError("Missing designs")
    if (
        not first
        and not (
            grade / ("full" if kind == "joint" else "all") / "summary.csv"
        ).is_file()
    ):
        raise ValueError("Wait for closed grade")
    return tables, 8 if first else n


def extract(kind, case, a, m, raw, rules):
    if kind == "joint":
        label = m if m == "raw" else "independent_" + m
        row = case[a][label]
        if not row["valid"]:
            return dict.fromkeys(FIELDS, 0)
        audit = case["audit"][a]
        if audit["outcome"] == "shared":
            audit = case["audit"]["geometry"]
        base = audit["base"]
        trace, records = base["trace"], base["rows"]
    else:
        if kind == "serial":
            row = case["legal"][a][m]
            base = case["paths"][case["paths"]["legal_" + a + "_source"]]
        else:
            row = case[a][m]
            base = case["paths"][a]
        trace, records = base["trace"], base["raw_scores"]
    if not row["valid"]:
        if row["t2"] or row["stable_cut"]:
            raise ValueError("Acceptance after failure")
        return dict.fromkeys(FIELDS, 0)
    if raw["status"] != "ok" or rules["status"] != "ok":
        raise ValueError("Missing drawing")
    return replay(raw["geometry"], rules, trace, records, row, m)


def run(kind, pred, grade, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    tables, n = read_inputs(kind, pred, grade, first)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "kind": kind,
            "input": digest(grade / "protocol.json"),
            "sources": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "rematch_coupled_images",
                    "score_stitch_program",
                    "summarize_visual_mates",
                )
            },
            "modules": {
                k: digest(Path("sewable/eval") / (k + ".py"))
                for k in ("stats", "sewability")
            },
        },
    )
    result = []
    for i in range(1, n + 1):
        path = grade / f"case_{i:03d}.json"
        old = digest(path)
        dest = out / path.name
        if not dest.exists():
            case = read(path)
            if case["rank"] != i:
                raise ValueError("Case order")
            r = {"rank": i, "unseen": case["unseen"], "source": old}
            for label, (a, m) in OPTIONS.items():
                if a == "base":
                    a = "plain" if kind == "slots" else "geometry"
                raw, rules = tables[a][i - 1]
                if raw["rank"] != i or rules["rank"] != i:
                    raise ValueError("Input order")
                r[label] = extract(kind, case, a, m, raw, rules)
            record_json(dest, r)
        item = read(dest)
        if item["rank"] != i or item["source"] != old:
            raise ValueError("Changed trace")
        result.append(item)
        if i % 50 == 0:
            print(i, flush=True)
    if n == 500 and sum(r["unseen"] for r in result) != 111:
        raise ValueError("Support")
    folder = out / ("first" if first else "all")
    totals, diffs = summarize(result)
    folder.mkdir(exist_ok=False)
    write(folder / "summary.csv", totals)
    write(folder / "paired.csv", diffs)
    print("complete", len(result), len(totals), len(diffs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("joint", "serial", "slots"))
    for k in ("pred", "grade", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))

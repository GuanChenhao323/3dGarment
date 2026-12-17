"""Within-structure program exchange with a common permutation across fits."""

import argparse
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from exchange_programs import RUNS
from grade_program_exchange import METRICS, VERIFY
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from scipy.optimize import linear_sum_assignment
from seam_fragments import signature


def assignment(a, maximize=False):
    return int(a[linear_sum_assignment(a, maximize=maximize)].sum())


def distribution(a):
    """Exact counts for all assignments of the integer primary endpoint."""
    n = len(a)
    if n > 13 or a.shape != (n, n) or a.dtype.kind not in "iu":
        raise ValueError("Expected a small integer group")
    if assignment(a) == assignment(a, True):
        return Counter({int(a.trace()): math.factorial(n)})
    dp = [Counter() for _ in range(1 << n)]
    dp[0][0] = 1
    for mask, counts in enumerate(dp[:-1]):
        row = mask.bit_count()
        for j in range(n):
            if not (mask >> j) & 1:
                out = dp[mask | (1 << j)]
                shift = int(a[row, j])
                for total, c in counts.items():
                    out[total + shift] += c
    if sum(dp[-1].values()) != math.factorial(n):
        raise ValueError("Lost permutations")
    return dp[-1]


def tail(matrices):
    observed = sum(int(a.trace()) for a in matrices)
    rng = np.random.default_rng(1212)
    null = np.zeros(10000, dtype=np.int64)
    counts = Counter({0: 1})
    for a in matrices:
        if len(a) == 1:
            null += int(a[0, 0])
        else:
            order = rng.permuted(np.tile(np.arange(len(a)), (len(null), 1)), axis=1)
            null += a[np.arange(len(a)), order].sum(1)
        block = distribution(a)
        merged = Counter()
        for s, c in counts.items():
            for t, v in block.items():
                merged[s + t] += c * v
        counts = merged
    mean = sum(Fraction(int(a.sum()), len(a)) for a in matrices)
    if (
        mean != Fraction(sum(s * n for s, n in counts.items()), sum(counts.values()))
        or observed not in counts
    ):
        raise ValueError("Incorrect support")
    exact = Fraction(
        sum(c for s, c in counts.items() if s >= observed), sum(counts.values())
    )
    return int((null >= observed).sum()), exact


def stat(blocks):
    actual = sum(int(a.trace()) for a in blocks)
    expected = sum(Fraction(int(a.sum()), len(a)) for a in blocks)
    lo = [assignment(a) for a in blocks]
    hi = [assignment(a, True) for a in blocks]
    if not (sum(lo) <= actual <= sum(hi) and sum(lo) <= expected <= sum(hi)):
        raise ValueError("Impossible totals")
    return (
        actual,
        expected,
        sum(lo),
        sum(hi),
        sum(a != b for a, b in zip(lo, hi, strict=True)),
    )


def groups(rows):
    by_id = {r["rank"]: r for r in rows}
    seen = set()
    result = []
    for i in sorted(by_id):
        if i in seen:
            continue
        r = by_id[i]
        ids = sorted(map(int, r["donors"]))
        if i not in ids or set(ids) & seen:
            raise ValueError("Non-partition")
        seen.update(ids)
        donors = np.array([r["donors"][str(j)] for j in ids])
        if donors.shape != (len(ids), len(RUNS)):
            raise ValueError("Missing seeds")
        values = []
        for j in ids:
            v = by_id[j]
            if v["donors"] != r["donors"] or set(v["scores"]) != set(donors.ravel()):
                raise ValueError("Mismatched donor menus")
            values.append(
                [
                    [[v["scores"][key][k] for k in METRICS] for key in row]
                    for row in donors
                ]
            )
        result.append((donors, np.array(values, dtype=np.int64)))
    if len(seen) != len(rows):
        raise ValueError("Duplicate recipient")
    return result


def tables(rows):
    gs = groups(rows)
    if len(rows) != 500 or len(gs) != 316 or sum(len(d) > 1 for d, _ in gs) != 64:
        raise ValueError("Changed cohort")
    report = []
    contrasts = []
    for j, seed in enumerate((*RUNS, "average")):
        pool = seed == "average"
        n = len(RUNS) if pool else 1
        exposed = sum(
            len(d) for d, _ in gs if len({tuple(x) if pool else x[j] for x in d}) > 1
        )
        if j == 0 and exposed != 121:
            raise ValueError("Different first fit")
        for col, m in enumerate(METRICS):
            blocks = [
                a[:, :, :, col].sum(2) if pool else a[:, :, j, col] for _, a in gs
            ]
            actual, expected, low, high, variable = stat(blocks)
            if m == "joint":
                contrasts.append(actual >= expected)
                if pool:
                    exceed, exact = tail(blocks)
                    positive = actual > expected
            if m == "verified" and pool:
                safe = actual >= expected
            report.append(
                {
                    "seed": seed,
                    "metric": m,
                    "n": len(rows),
                    "groups": len(gs),
                    "exposed": exposed,
                    "variable": variable,
                    "observed": actual,
                    "seeds": n,
                    "expected_num": expected.numerator,
                    "expected_den": expected.denominator,
                    "minimum": low,
                    "maximum": high,
                }
            )
    decision = [
        {
            "permutations": 10000,
            "as_high": exceed,
            "tail_ppm": round(1e6 * (1 + exceed) / 10001),
            "exact_ppm": round(1000000 * exact),
            "positive": int(positive),
            "consistent": int(all(contrasts)),
            "verified_safe": int(safe),
            "advance": int(
                positive and (exceed + 1) / 10001 <= 0.05 and safe and all(contrasts)
            ),
        }
    ]
    return {"program_exchange.csv": report, "program_exchange_decision.csv": decision}


def run(root, published):
    private(root)
    scored = root / "exchange_grade"
    source = root / "program_exchange"
    a, idx = inputs(scored, "all", "grade_program_exchange")
    b, fi = inputs(source, "all", "exchange_programs")
    if not (
        a["plan"] == b["plan"] == digest(Path("docs/program-exchange.md"))
        and a["sources"]["typed_verify"] == VERIFY
        and a["sources"]["program_exchange"]
        == digest(source / "all/done.json")
        == "bb873664f6b903f13580160c96f5246a0aac2078cb0e39effa46b1bad3e8f888"
    ):
        raise ValueError("Changed run")
    rows = []
    for i in range(1, 501):
        r = checked(scored, idx, i)
        v = checked(source, fi, i)
        if (
            r["donors"] != v["donors"]
            or r["input"]["program_exchange"] != fi[f"case_{i:03d}.json"]
        ):
            raise ValueError("Different donor map")
        rows.append(r)
    data = tables(rows)
    out = root / "exchange_report"
    stamp = {
        "code": digest(Path(__file__)),
        "helpers": {**a["helpers"], **signature(("grade_program_exchange",))},
        "plan": a["plan"],
        "source": digest(scored / "all/done.json"),
    }
    if published:
        old, _ = inputs(out, "all", Path(__file__).stem)
        if old != stamp or any(
            render(t) != (out / "all" / k).read_bytes()
            or render(t) != (Path("reports") / k).read_bytes()
            for k, t in data.items()
        ):
            raise ValueError("Changed aggregate")
        print("Verified donor exchange")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    finish(out, "all", {}, data)
    print(render(data["program_exchange.csv"][-9:]).decode())
    print(render(data["program_exchange_decision.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))

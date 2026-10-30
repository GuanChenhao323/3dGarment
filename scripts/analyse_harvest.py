#!/usr/bin/env python
"""Aggregate a harvest run (harvest_index.jsonl + *.constraints.json) for the E0 report.

    python scripts/analyse_harvest.py --harvest ~/sim_outputs/harvest_pilot200 [--out stats.json]

Prints: modes, errors grouped by message, reinstantiation match rate, per-type pass/fail and residuals from the
consistency check, coverage (any / harvested), the worst failing constraint types with example ids, and the
unresolved / uncovered event counts kept in graph.meta.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--harvest", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tol", type=float, default=0.5)
    a = ap.parse_args(argv)
    from sewable.core import ConstraintGraph, Pattern
    from sewable.harvest.consistency import check_consistency

    h = Path(a.harvest).expanduser()
    rows = [json.loads(l) for l in (h / "harvest_index.jsonl").read_text().splitlines() if l.strip()]
    modes = collections.Counter(r.get("mode") for r in rows)
    errs = collections.Counter((r.get("error") or r.get("hooks_error") or "")[:160] for r in rows
                               if r.get("error") or r.get("hooks_error"))
    reinst = [r.get("reinstantiation") for r in rows if r.get("reinstantiation")]
    match = sum(bool(x.get("match")) for x in reinst)
    mismatch_kinds = collections.Counter()
    devs = []
    for x in reinst:
        if not x.get("match"):
            mismatch_kinds["panels" if not x.get("panels_match") else
                           "vertex_count" if x.get("vertex_count_mismatch") else
                           "stitch_count" if x["n_stitches"][0] != x["n_stitches"][1] else "vertex_dev"] += 1
        devs.append(x.get("max_vertex_dev_mm", 0.0))

    by_type = collections.defaultdict(lambda: collections.Counter())
    fail_examples = collections.defaultdict(list)
    res_by_type = collections.defaultdict(list)
    n_st = cov = cov_h = 0
    unresolved = collections.Counter()
    uncovered = 0
    n_ok = n_pat = 0
    for f in sorted(h.glob("*.constraints.json")):
        sid = f.name[: -len(".constraints.json")]
        pf = f.with_name(sid + ".pattern.json")
        if not pf.exists():
            continue
        p, g = Pattern.load(pf), ConstraintGraph.load(f)
        r = check_consistency(p, g, tol_mm=a.tol)
        n_pat += 1
        n_ok += r["all_pass"]
        n_st += r["n_stitches"]
        cov += round(r["coverage"] * r["n_stitches"])
        cov_h += round(r["coverage_harvested"] * r["n_stitches"])
        for it in r["per_constraint"]:
            key = f"{it['type']}/{it['provenance']}"
            by_type[key][it["status"]] += 1
            if isinstance(it.get("residual_mm"), float):
                res_by_type[key].append(it["residual_mm"])
            if it["status"] == "fail" and len(fail_examples[key]) < 4:
                fail_examples[key].append({"sample": sid, "id": it["id"], "residual_mm": it.get("residual_mm"),
                                           "detail": str(it.get("detail"))[:200]})
        for u in (g.meta or {}).get("unresolved", []):
            unresolved[str(u.get("kind", u))[:60] if isinstance(u, dict) else str(u)[:60]] += 1
        uncovered += len((g.meta or {}).get("uncovered_stitches", []))

    def q(v, p):
        v = sorted(v)
        return v[min(len(v) - 1, int(p * len(v)))] if v else None

    out = {
        "n_index_rows": len(rows), "modes": dict(modes), "errors": dict(errs.most_common(10)),
        "reinstantiation": {"n": len(reinst), "match": match, "mismatch_kinds": dict(mismatch_kinds),
                            "max_vertex_dev_mm_p50": q(devs, 0.5), "max_vertex_dev_mm_p95": q(devs, 0.95)},
        "n_patterns": n_pat, "all_pass": n_ok, "n_stitches": n_st,
        "coverage_any": cov / n_st if n_st else None, "coverage_harvested": cov_h / n_st if n_st else None,
        "uncovered_stitches": uncovered, "unresolved_events": dict(unresolved.most_common(10)),
        "by_type": {k: dict(v) for k, v in sorted(by_type.items())},
        "residual_p50_p95_max": {k: [q(v, .5), q(v, .95), max(v)] for k, v in sorted(res_by_type.items()) if v},
        "fail_examples": dict(fail_examples),
    }
    s = json.dumps(out, indent=1, default=str)
    print(s)
    if a.out:
        Path(a.out).expanduser().write_text(s)


if __name__ == "__main__":
    main()

"""D-042 step (i): the geometry-text round trip in vocabulary v2 over a shard set.

For every garment: pattern_to_text -> text_to_pattern, decoded length error of every edge by type (max must stay
<= 1.3 mm), the GT constraint target decoded against the geometry text (schema violations must be 0, as the
ablation grader counts them), and, on every --grammar-every-th garment, the full text against the EBNF grammar.

usage: python scripts/arc_v2_check.py SHARDS_DIR OUT_JSON [--grammar-every 50] [--limit N]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sewable.core.constraints import ConstraintGraph  # noqa: E402
from sewable.core.pattern import Pattern  # noqa: E402
from sewable.gen.grammar_check import conforms  # noqa: E402
from sewable.gen.schema import (constraints_text, geometry_text, pattern_to_text, schema_violations,  # noqa: E402
                                text_to_pattern, _safe_name, arc_sagitta)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shards")
    ap.add_argument("out")
    ap.add_argument("--grammar-every", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    errs = defaultdict(list)
    worst = {}
    n = 0
    viol = Counter()
    n_viol = 0
    n_unmapped = 0
    n_not_idem = 0
    n_flat = 0
    n_kind_change = Counter()
    g_checked = g_fail = 0
    full_problems = Counter()
    for f in sorted(glob.glob(os.path.join(a.shards, "*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            pat = Pattern.from_json(rec["pattern"])
            gr = ConstraintGraph.from_json(rec["constraints"])
            n += 1
            text = pattern_to_text(pat, gr)
            q, h, probs = text_to_pattern(text)
            n_not_idem += int(pattern_to_text(q, h) != text)
            n_flat += sum(1 for pp in pat.panels.values() for e in pp.edges
                          if e.kind == "arc" and abs(arc_sagitta(e)) < 0.05)
            for p in probs:
                full_problems[p.split(":")[0]] += 1
            taken: set = set()
            names = {nm: _safe_name(nm, taken) for nm in pat.panels}
            for nm, p in pat.panels.items():
                qp = q.panels.get(names[nm])
                if qp is None or qp.n_edges() != p.n_edges():
                    n_unmapped += 1
                    continue
                for k, (e, d) in enumerate(zip(p.edges, qp.edges)):
                    kind = e.kind
                    if d.kind != kind:
                        n_kind_change[f"{kind}->{d.kind}"] += 1
                    err = abs(d.length() - e.length())
                    errs[kind].append(err)
                    if err > worst.get(kind, (0.0,))[0]:
                        worst[kind] = (err, rec["id"], nm, k)
            geo = geometry_text(pat, gr)
            _, _, cprobs = text_to_pattern(constraints_text(pat, gr), geometry_text=geo, provenance="harvested")
            v = schema_violations(cprobs)
            if v:
                n_viol += 1
                for x in v:
                    viol[x.split(":")[0]] += 1
            if a.grammar_every and n % a.grammar_every == 0:
                g_checked += 1
                g_fail += int(not conforms(text))
            if a.limit and n >= a.limit:
                break
        if a.limit and n >= a.limit:
            break

    res = {"garments": n,
           "edge_length_error_mm": {k: {"n": len(v), "p50": float(np.percentile(v, 50)),
                                        "p99": float(np.percentile(v, 99)), "max": float(np.max(v)),
                                        "n_gt1": int(sum(x > 1 for x in v)), "n_gt1.3": int(sum(x > 1.3 for x in v))}
                                    for k, v in sorted(errs.items())},
           "worst": {k: {"err": w[0], "id": w[1], "panel": w[2], "edge": w[3]} for k, w in worst.items()},
           "max_error_all_types": float(max(np.max(v) for v in errs.values())),
           "edge_kind_changes": dict(n_kind_change),
           "near_flat_arcs_written_as_line": n_flat,
           "texts_not_idempotent": n_not_idem,
           "panels_unmapped": n_unmapped,
           "full_text_problems": dict(full_problems),
           "gt_schema_rejections": n_viol, "gt_violation_reasons": dict(viol),
           "grammar_checked": g_checked, "grammar_failed": g_fail}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

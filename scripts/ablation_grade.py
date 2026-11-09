#!/usr/bin/env python
"""Grade one arm's val generations for the 20 Nov ablation (docs/ablation_plan_20nov.md, D-029, D-030).

    python scripts/ablation_grade.py --raw ~/sim_outputs/abl/control_s0/raw.jsonl \
        --view a=~/sim_outputs/sft/clean/sft.val.jsonl --view b=~/sim_outputs/sft/f3ii/sft.val.jsonl \
        --out ~/sim_outputs/abl/control_s0/grade.json [--compare ~/sim_outputs/abl/control_s1/grade.json]

Every view is a set of target records keyed by record id. View (a) is the frozen D-019 val targets. View (b) is the
complete targets, with the excluded relations carried as declared. All grading is as declared (iron rule 1). Per
view, over the records present in both the raw file and the view (missing ids are listed):
- constraint P/R and per-type recall (`train.evaluate_generations` on the D-005 types);
- D-026 schema rejection rate with reasons, and the bare-stitch share per stitch;
- gather type recall, full recall, and the seam-line residual |La / r_pred - Lb| on the GT geometry (p50, share
  <= 3 mm);
- with a second view: recall on the relations present in this view but not in the first (the carried relations)
  and the type the prediction declared on their edge pair;
- with --forced (D-030 §3(a), `force_complete.py` provenance): the appended relations as their own row (count, type
  accuracy against the GT relation on the same edge pair, seam_equal share, seam-line residual of appended
  gathers, stitches left bare and why).
- the F1 ratio-shortcut guard (plan §4): each GT ease / gather relation gets the pure threshold type from its
  measured length ratio (long / short <= 1.08 ease, else gather). Reported: the share of the model's ease / gather
  decisions on those edge pairs that agree with the threshold, and per-type recall on the subset where the GT type
  disagrees with it (following the ratio is wrong there);
- with a second view: per-type recall split into relations also in the first view (original) and carried ones;
- with --rules (D-033 (b), the harvest shards the view was built from): the seam-level all-correct share. A program
  rule (`meta.rule_seq` of the harvested relations) is correct iff every one of its stitches' GT seam relations in
  this view is matched as declared (type, and factor within the D-027 tolerance); the denominator is the rules with
  at least one seam relation in the view, reported overall and by rule size (1, 2, 3, 4-9, >=10 stitches).
Per-record counts are kept, so `--compare` can give a paired bootstrap of this arm minus another arm.

View check (D-042 iii item 3): before grading, every view must match the records the predictions were made from
(`--pred-records`, default `records` in the summary.json beside --raw) in input condition (`meta.perturb_geometry`)
and geometry-text vocabulary (`meta.vocab`, or read from the arc items when unstamped), record by record; the run
stops otherwise. A target-only view of another condition is exempted by name with --allow-view-mismatch.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

SEAM = ("seam_equal", "ease", "gather")
TYPES = ("seam_equal", "ease", "gather", "mirror", "dart", "dimension", "tangent", "notch_pair")
RULE_BUCKETS = ("1", "2", "3", "4-9", ">=10")
RATIO_EASE_MAX = 1.08   # plan §4 threshold: ease <= 1.08 < gather


def _bucket(n: int) -> str:
    return str(n) if n <= 3 else ("4-9" if n <= 9 else ">=10")


def rule_index(shards_dir: str, ids) -> Dict[str, Dict[frozenset, Any]]:
    """garment id -> {edge-pair key in SGSL names: rule_seq} for the harvested seam relations (D-033 (b))."""
    import glob
    from sewable.gen.schema import _safe_name

    ids, out = set(ids), {}
    for f in sorted(glob.glob(os.path.join(os.path.expanduser(shards_dir), "*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["id"] not in ids:
                    continue
                taken: set = set()
                pname = {n: _safe_name(n, taken) for n in r["pattern"]["panels"]}
                idx = {}
                for c in r["constraints"]["constraints"]:
                    seq = c.get("meta", {}).get("rule_seq")
                    if c["type"] in SEAM and seq is not None:
                        a, b = c["args"]["a"], c["args"]["b"]
                        idx[frozenset(((pname[a[0]], int(a[1])), (pname[b[0]], int(b[1]))))] = seq
                out[r["id"]] = idx
    return out


_V1_ARC = re.compile(r'\[\\*"arc\\*",-?[0-9.]+,[01],\\*"[LR]\\*"\]')
_ANY_ARC = re.compile(r'\[\\*"arc\\*",')


def record_vocab(rec: Dict[str, Any]) -> str | None:
    """The geometry-text vocabulary of a record: `meta.vocab` when stamped (from faf6159), else read from the arc items
    of its geometry text (v1 `["arc",r,large,side]`, v2 `["arc",s]`); None when the text has no arc to tell."""
    v = (rec.get("meta") or {}).get("vocab")
    if v:
        return v
    geo = rec.get("geometry_text")
    if not isinstance(geo, str):
        geo = json.dumps(geo) if geo is not None else ""
    if _V1_ARC.search(geo):
        return "sgsl-1"
    if _ANY_ARC.search(geo):
        return "sgsl-2"
    return None


def check_views(pred_recs: List[Dict[str, Any]], views: List[List[str]], exempt=()) -> Dict[str, Any]:
    """D-042 (iii) item 3: every view must match the prediction input records in input condition (the perturbation
    record, `meta.perturb_geometry`) and in vocabulary, record by record over the shared ids. Returns the report;
    the caller exits on a mismatch unless the view is named in `exempt`."""
    from sewable.gen.train import read_jsonl

    pred = {r["id"]: r for r in pred_recs}
    pv = Counter(record_vocab(r) for r in pred.values())
    rep: Dict[str, Any] = {"prediction_vocab": dict(pv), "views": {}}
    for name, path in views:
        n = cond = voc = 0
        for r in read_jsonl(os.path.expanduser(path)):
            p = pred.get(r["id"])
            if p is None:
                continue
            n += 1
            cond += (r.get("meta") or {}).get("perturb_geometry") != (p.get("meta") or {}).get("perturb_geometry")
            a, b = record_vocab(r), record_vocab(p)
            voc += a is not None and b is not None and a != b
        rep["views"][name] = {"shared": n, "condition_mismatch": cond, "vocab_mismatch": voc,
                              "exempt": name in exempt, "ok": n > 0 and cond == 0 and voc == 0}
    return rep


def _edge_key(c) -> frozenset:
    return frozenset((tuple(c.args["a"]), tuple(c.args["b"])))


def grade_view(raw: Dict[str, Dict[str, Any]], recs: List[Dict[str, Any]], base: Dict[str, Dict[str, Any]] = None,
               forced: Dict[str, List[Dict[str, Any]]] = None,
               rules: Dict[str, Dict[frozenset, Any]] = None) -> Dict[str, Any]:
    from sewable.check.seamline import seam_line_residual
    from sewable.eval.sewability import _violation_kinds
    from sewable.gen.metrics import constraint_pr
    from sewable.gen.schema import schema_violations, text_to_pattern
    from sewable.gen.train import evaluate_generations, target_of

    recs = [r for r in recs if r["id"] in raw]
    outs = [raw[r["id"]]["text"] for r in recs]
    ev = evaluate_generations(recs, outs, check_grammar=False, types=TYPES)
    per: List[Dict[str, Any]] = []
    reasons: Counter = Counter()
    mm: List[float] = []
    carried = {"n": 0, "tp": 0, "pred_type": Counter()}
    prov = {k: {t: [0, 0] for t in SEAM} for k in ("original", "carried")}
    app = {"n": 0, "type_ok": 0, "seam_equal": 0, "not_forced": Counter(), "gt_type": Counter(), "gather_mm": []}
    for rec, text in zip(recs, outs):
        geo = rec["geometry_text"]
        tp_, tg_, _ = text_to_pattern(target_of(rec), geometry_text=geo, provenance="harvested")
        _, gp, probs = text_to_pattern(text, geometry_text=geo)
        res = constraint_pr(gp, tg_, types=TYPES)
        matched = {g for _, g in res["matches"]}
        viol = schema_violations(probs)
        if viol:
            reasons.update(_violation_kinds(viol))
        row = {"id": rec["id"], "tp": res["overall"]["tp"], "n_pred": res["overall"]["n_pred"],
               "n_gt": res["overall"]["n_gt"], "rejected": int(bool(viol)),
               "bare": sum("has no seam relation" in str(p) for p in probs), "stitches": len(tp_.stitches),
               "per_type": {t: [v["tp"], v["n_pred"], v["n_gt"]] for t, v in res["per_type"].items()},
               "gather_gt": 0, "gather_full": 0, "gather_type": 0, "gather_le3": 0,
               "ratio_pred": 0, "ratio_agree": 0, "disagree": {"ease": [0, 0], "gather": [0, 0]}}
        pred_by_edge = {}
        for c in gp.constraints:
            if c.type in SEAM:
                pred_by_edge.setdefault(_edge_key(c), c)
        for g in tg_.constraints:
            if g.type not in ("ease", "gather"):
                continue
            la, lb = float(tp_.edge(tuple(g.args["a"])).length()), float(tp_.edge(tuple(g.args["b"])).length())
            thr = "ease" if max(la, lb) / max(min(la, lb), 1e-9) <= RATIO_EASE_MAX else "gather"
            c = pred_by_edge.get(_edge_key(g))
            if c is not None and c.type in ("ease", "gather"):
                row["ratio_pred"] += 1
                row["ratio_agree"] += c.type == thr
            if g.type != thr:
                row["disagree"][g.type][0] += g.id in matched
                row["disagree"][g.type][1] += 1
        for g in tg_.by_type("gather"):
            row["gather_gt"] += 1
            row["gather_full"] += g.id in matched
            c = pred_by_edge.get(_edge_key(g))
            if c is not None and c.type == "gather":
                row["gather_type"] += 1
                a, b = c.args["a"], c.args["b"]
                la, lb = float(tp_.edge(tuple(a)).length()), float(tp_.edge(tuple(b)).length())
                r = seam_line_residual("gather", la, lb, float(c.args["r"]))
                mm.append(r)
                row["gather_le3"] += r <= 3.0
        if base is not None and rec["id"] in base:
            _, gb, _ = text_to_pattern(target_of(base[rec["id"]]), geometry_text=geo, provenance="harvested")
            have = {(_edge_key(c), c.type) for c in gb.constraints if c.type in SEAM}
            for g in tg_.constraints:
                if g.type in SEAM:
                    cell = prov["original" if (_edge_key(g), g.type) in have else "carried"][g.type]
                    cell[0] += g.id in matched
                    cell[1] += 1
                if g.type in SEAM and (_edge_key(g), g.type) not in have:
                    carried["n"] += 1
                    carried["tp"] += g.id in matched
                    c = pred_by_edge.get(_edge_key(g))
                    carried["pred_type"][f"{g.type}->{c.type if c is not None else 'none'}"] += 1
        for f in (forced or {}).get(rec["id"], []):
            if not f.get("forced"):
                app["not_forced"][f.get("reason", "?")] += 1
                continue
            gt = {_edge_key(g): g for g in tg_.constraints if g.type in SEAM}.get(frozenset((tuple(f["a"]), tuple(f["b"]))))
            app["n"] += 1
            app["seam_equal"] += f["type"] == "seam_equal"
            app["type_ok"] += gt is not None and gt.type == f["type"]
            app["gt_type"][f"{gt.type if gt is not None else 'none'}->{f['type']}"] += 1
            if f["type"] == "gather":
                la, lb = float(tp_.edge(tuple(f["a"])).length()), float(tp_.edge(tuple(f["b"])).length())
                app["gather_mm"].append(seam_line_residual("gather", la, lb, float(f["factor"])))
        if rules is not None:
            ridx = rules.get(rec.get("garment_id", rec["id"].split(":")[0]), {})
            groups: Dict[Any, List[bool]] = {}
            for g in tg_.constraints:
                if g.type in SEAM:
                    k = _edge_key(g)
                    groups.setdefault(ridx.get(k, ("unmapped", k)), []).append(g.id in matched)
            row["rules"] = {b: [0, 0] for b in RULE_BUCKETS}
            row["rules_unmapped"] = sum(isinstance(k, tuple) and k[:1] == ("unmapped",) for k in groups)
            for ok in groups.values():
                cell = row["rules"][_bucket(len(ok))]
                cell[0] += all(ok)
                cell[1] += 1
        per.append(row)
    n_st = sum(r["stitches"] for r in per)
    g_gt = sum(r["gather_gt"] for r in per)
    out = {"n": len(recs), "precision": ev["constraint_precision"], "recall": ev["constraint_recall"],
           "per_type_recall": {t: v["recall"] for t, v in ev["per_type"].items()},
           "schema_rejection_rate": ev["schema_rejection_rate"], "rejection_reasons": dict(reasons),
           "bare_share": sum(r["bare"] for r in per) / max(n_st, 1),
           "gather": {"n_gt": g_gt, "full_recall": sum(r["gather_full"] for r in per) / max(g_gt, 1),
                      "type_recall": sum(r["gather_type"] for r in per) / max(g_gt, 1),
                      "residual_p50_mm": float(np.median(mm)) if mm else None,
                      "le3mm_share": float(np.mean(np.asarray(mm) <= 3.0)) if mm else None},
           "ratio_guard": {"pred_decisions": sum(r["ratio_pred"] for r in per),
                           "agree_share": sum(r["ratio_agree"] for r in per) / max(sum(r["ratio_pred"] for r in per), 1),
                           "disagree_recall": {t: {"n": sum(r["disagree"][t][1] for r in per),
                                                   "recall": (sum(r["disagree"][t][0] for r in per)
                                                              / max(sum(r["disagree"][t][1] for r in per), 1))}
                                               for t in ("ease", "gather")}},
           "per_record": per}
    if rules is not None:
        tot = {b: [sum(r["rules"][b][i] for r in per) for i in (0, 1)] for b in RULE_BUCKETS}
        n_r = sum(v[1] for v in tot.values())
        n2 = sum(tot[b][1] for b in RULE_BUCKETS[1:])
        out["seam_level"] = {"rules": n_r, "all_correct": sum(v[0] for v in tot.values()) / max(n_r, 1),
                             "rules_ge2": n2,
                             "all_correct_ge2": sum(tot[b][0] for b in RULE_BUCKETS[1:]) / n2 if n2 else None,
                             "by_size": {b: {"rules": v[1], "all_correct": v[0] / v[1] if v[1] else None}
                                         for b, v in tot.items()},
                             "unmapped_relations_as_own_rule": sum(r["rules_unmapped"] for r in per)}
    if forced is not None:
        gm = np.asarray(app["gather_mm"])
        out["appended"] = {"n": app["n"], "type_accuracy": app["type_ok"] / max(app["n"], 1),
                           "seam_equal_share": app["seam_equal"] / max(app["n"], 1),
                           "gt_to_declared": dict(app["gt_type"]), "not_forced": dict(app["not_forced"]),
                           "gather_n": int(gm.size), "gather_residual_p50_mm": float(np.median(gm)) if gm.size else None,
                           "gather_le3mm_share": float(np.mean(gm <= 3.0)) if gm.size else None}
    if base is not None:
        out["carried"] = {"n": carried["n"], "recall": carried["tp"] / max(carried["n"], 1),
                          "pred_type": dict(carried["pred_type"])}
        out["recall_by_provenance"] = {k: {t: {"n": v[1], "recall": v[0] / v[1] if v[1] else None}
                                           for t, v in d.items()} for k, d in prov.items()}
    return out


def _metrics(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    tp = sum(r["tp"] for r in rows)
    m = {"precision": tp / max(sum(r["n_pred"] for r in rows), 1), "recall": tp / max(sum(r["n_gt"] for r in rows), 1),
         "rejection": float(np.mean([r["rejected"] for r in rows])),
         "bare_share": sum(r["bare"] for r in rows) / max(sum(r["stitches"] for r in rows), 1)}
    for t in TYPES:
        v = [r["per_type"].get(t, [0, 0, 0]) for r in rows]
        if sum(x[2] for x in v):
            m[f"recall_{t}"] = sum(x[0] for x in v) / sum(x[2] for x in v)
    g = sum(r["gather_type"] for r in rows)
    if g:
        m["gather_le3mm_share"] = sum(r["gather_le3"] for r in rows) / g
    n = sum(r.get("ratio_pred", 0) for r in rows)
    if n:
        m["ratio_agree_share"] = sum(r["ratio_agree"] for r in rows) / n
    for t in ("ease", "gather"):
        v = [r["disagree"][t] for r in rows if "disagree" in r]
        if sum(x[1] for x in v):
            m[f"recall_disagree_{t}"] = sum(x[0] for x in v) / sum(x[1] for x in v)
    if rows and all("rules" in r for r in rows):
        n = sum(r["rules"][b][1] for r in rows for b in RULE_BUCKETS)
        if n:
            m["rule_all_correct"] = sum(r["rules"][b][0] for r in rows for b in RULE_BUCKETS) / n
        n2 = sum(r["rules"][b][1] for r in rows for b in RULE_BUCKETS[1:])
        if n2:   # D-035: the paper's headline pair is "all" and "size >= 2"
            m["rule_all_correct_ge2"] = sum(r["rules"][b][0] for r in rows for b in RULE_BUCKETS[1:]) / n2
        for b in RULE_BUCKETS:
            nb = sum(r["rules"][b][1] for r in rows)
            if nb:
                m[f"rule_all_correct_{b}"] = sum(r["rules"][b][0] for r in rows) / nb
    return m


def paired_bootstrap(a: List[Dict[str, Any]], b: List[Dict[str, Any]], n_boot: int = 2000, seed: int = 0
                     ) -> Dict[str, Dict[str, float]]:
    """a minus b on the records both arms graded: point difference and 95 % percentile interval."""
    ib = {r["id"]: r for r in b}
    pairs = [(r, ib[r["id"]]) for r in a if r["id"] in ib]
    A, B = [p[0] for p in pairs], [p[1] for p in pairs]
    ma, mb = _metrics(A), _metrics(B)
    rng = np.random.default_rng(seed)
    keys = sorted(set(ma) & set(mb))
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, len(pairs), len(pairs))
        sa, sb = _metrics([A[i] for i in idx]), _metrics([B[i] for i in idx])
        for k in keys:
            if k in sa and k in sb:
                draws[k].append(sa[k] - sb[k])
    return {k: {"diff": ma[k] - mb[k], "lo": float(np.percentile(draws[k], 2.5)),
                "hi": float(np.percentile(draws[k], 97.5)), "n": len(pairs)} for k in keys if draws[k]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--view", action="append", required=True, help="name=records.jsonl; the first view is the base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", default=None, help="grade.json of another arm: paired bootstrap per view")
    ap.add_argument("--forced", default=None, help="forced.jsonl from force_complete.py (appended-relation row)")
    ap.add_argument("--rules", default=None, help="harvest shards dir (D-033 (b) seam-level view via meta.rule_seq)")
    ap.add_argument("--pred-records", default=None,
                    help="the records the predictions were made from (default: `records` in summary.json beside --raw)")
    ap.add_argument("--allow-view-mismatch", action="append", default=[], metavar="NAME",
                    help="view exempt from the input-condition / vocabulary check (e.g. a clean target-only view); "
                         "recorded in the output")
    a = ap.parse_args(argv)
    from sewable.gen.train import read_jsonl

    raw = {}
    for line in open(os.path.expanduser(a.raw)):
        x = json.loads(line)
        raw[x["id"]] = x
    views = [v.split("=", 1) for v in a.view]
    pred_path = a.pred_records
    if pred_path is None:
        summ = os.path.join(os.path.dirname(os.path.expanduser(a.raw)), "summary.json")
        if not os.path.exists(summ):
            sys.exit(f"view check: no --pred-records and no {summ}; cannot check input condition and vocabulary")
        pred_path = json.load(open(summ))["records"]
    pred_recs = [r for r in read_jsonl(os.path.expanduser(pred_path)) if r["id"] in raw]
    checks = check_views(pred_recs, views, a.allow_view_mismatch)
    checks["prediction_records"] = pred_path
    print("view check", json.dumps(checks))
    bad = [n for n, v in checks["views"].items() if not v["ok"] and not v["exempt"]]
    if bad:
        sys.exit(f"view check FAILED for {bad}: the view's input condition or vocabulary does not match the "
                 f"prediction records {pred_path}; name the right view, or --allow-view-mismatch for a "
                 f"target-only view")
    base_name, base_path = views[0]
    base = {r["id"]: r for r in read_jsonl(os.path.expanduser(base_path))}
    forced = None
    if a.forced:
        forced = {}
        for line in open(os.path.expanduser(a.forced)):
            f = json.loads(line)
            forced.setdefault(f["id"], []).append(f)
    rules = None
    if a.rules:
        rules = rule_index(a.rules, {r.get("garment_id", r["id"].split(":")[0]) for r in base.values()})
    out: Dict[str, Any] = {"raw": a.raw, "view_check": checks, "views": {}}
    for name, path in views:
        recs = read_jsonl(os.path.expanduser(path))
        g = grade_view(raw, recs, None if name == base_name else base, forced, rules)
        g["missing"] = sorted(r["id"] for r in recs if r["id"] not in raw)
        g["records"] = path
        out["views"][name] = g
    if a.compare:
        other = json.load(open(os.path.expanduser(a.compare)))
        out["compare"] = {"against": a.compare,
                          **{n: paired_bootstrap(v["per_record"], other["views"][n]["per_record"])
                             for n, v in out["views"].items() if n in other["views"]}}
    with open(os.path.expanduser(a.out), "w") as f:
        json.dump(out, f, indent=1, default=str)
    for n, v in out["views"].items():
        print(n, json.dumps({k: v[k] for k in ("n", "precision", "recall", "schema_rejection_rate", "bare_share",
                                                "per_type_recall", "rejection_reasons", "gather") if k in v}
                            | {k: v[k] for k in ("carried", "recall_by_provenance", "ratio_guard", "appended", "seam_level") if k in v}, default=str))
    if a.compare:
        for n in out["compare"]:
            if n != "against":
                print("compare", n, json.dumps({k: [round(x["diff"], 4), round(x["lo"], 4), round(x["hi"], 4)]
                                                for k, x in out["compare"][n].items()}))


if __name__ == "__main__":
    main()
